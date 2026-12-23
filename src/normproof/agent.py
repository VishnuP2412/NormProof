import hashlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from normproof.baseline import build_prompt, generate_answer
from normproof.config import get_embedding_settings, get_generation_settings
from normproof.retrieve import follow_reference, get_article, search
from normproof.trace import append_jsonl_trace
from normproof.verify import (
    build_verification_prompt,
    verification_response_schema,
    verify_answer,
)


REGULATION_ALIASES = {
    "ai act": "ai_act",
    "eu ai act": "ai_act",
    "artificial intelligence act": "ai_act",
    "gdpr": "gdpr",
    "general data protection regulation": "gdpr",
    "both": "both",
}
ACTION_RESPONSE_SCHEMA = {
    "type": "object",
    "oneOf": [
        {
            "type": "object",
            "properties": {
                "action": {"const": "search"},
                "arguments": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "minLength": 1,
                            "maxLength": 240,
                        },
                        "regulation": {"type": "string"},
                    },
                    "required": ["query"],
                    "additionalProperties": False,
                },
            },
            "required": ["action", "arguments"],
            "additionalProperties": False,
        },
        {
            "type": "object",
            "properties": {
                "action": {"const": "get_article"},
                "arguments": {
                    "type": "object",
                    "properties": {
                        "article": {
                            "anyOf": [
                                {
                                    "type": "string",
                                    "pattern": r"^\d+[a-z]?$",
                                },
                                {"type": "integer", "minimum": 1},
                            ]
                        },
                        "regulation": {"type": "string"},
                        "language": {"type": "string"},
                    },
                    "required": ["article"],
                    "additionalProperties": False,
                },
            },
            "required": ["action", "arguments"],
            "additionalProperties": False,
        },
        {
            "type": "object",
            "properties": {
                "action": {"const": "follow_reference"},
                "arguments": {
                    "type": "object",
                    "properties": {
                        "source_chunk_id": {"type": "string", "minLength": 1},
                        "target_article_number": {
                            "anyOf": [
                                {
                                    "type": "string",
                                    "pattern": r"^\d+[a-z]?$",
                                },
                                {"type": "integer", "minimum": 1},
                            ]
                        },
                        "regulation": {"type": "string"},
                        "language": {"type": "string"},
                    },
                    "required": ["source_chunk_id", "target_article_number"],
                    "additionalProperties": False,
                },
            },
            "required": ["action", "arguments"],
            "additionalProperties": False,
        },
        {
            "type": "object",
            "properties": {
                "action": {"const": "answer"},
                "arguments": {
                    "type": "object",
                    "properties": {},
                    "additionalProperties": False,
                },
            },
            "required": ["action", "arguments"],
            "additionalProperties": False,
        },
    ],
}


def _normalize_regulation(value):
    if not isinstance(value, str):
        return None
    normalized = value.strip().casefold().replace("_", " ").replace("-", " ")
    return REGULATION_ALIASES.get(normalized, normalized if normalized == "both" else None)


def _is_explicit_abstention(answer):
    if not isinstance(answer, str):
        return False
    normalized = answer.strip().casefold()
    return normalized.startswith(
        (
            "the provided legal texts do not establish an answer",
            "insufficient evidence.",
        )
    )


class Agent:
    """Run a bounded, tool-using legal evidence workflow."""

    VERIFICATION_TOKEN_RESERVE = 512
    VERIFICATION_REFUSAL = (
        "Insufficient evidence. The generated answer could not be verified "
        "against the retrieved legal text."
    )

    ALLOWED_ACTIONS = {
        "search",
        "get_article",
        "follow_reference",
        "answer",
    }

    def __init__(
        self,
        question,
        index_file,
        language,
        regulation=None,
        top_k=5,
        max_steps=4,
        model=None,
        embed_model=None,
        max_output_tokens=4096,
        final_answer_reserve=512,
        trace_path=Path("eval/results/agent_traces.jsonl"),
    ):
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string")
        if not isinstance(index_file, Path):
            raise TypeError("index_file must be a pathlib.Path")
        if language not in ("en", "de"):
            raise ValueError("language must be 'en' or 'de'")
        if regulation not in (None, "ai_act", "gdpr"):
            raise ValueError("regulation must be None, 'ai_act', or 'gdpr'")
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        if not isinstance(max_steps, int) or isinstance(max_steps, bool) or max_steps < 1:
            raise ValueError("max_steps must be a positive integer")
        if (
            not isinstance(max_output_tokens, int)
            or isinstance(max_output_tokens, bool)
            or max_output_tokens < 1
        ):
            raise ValueError("max_output_tokens must be a positive integer")
        if (
            not isinstance(final_answer_reserve, int)
            or isinstance(final_answer_reserve, bool)
            or final_answer_reserve < 1
            or final_answer_reserve >= max_output_tokens
        ):
            raise ValueError(
                "final_answer_reserve must be positive and less than "
                "max_output_tokens"
            )
        if trace_path is not None and not isinstance(trace_path, Path):
            raise TypeError("trace_path must be a pathlib.Path or None")

        self.question = question
        self.index_file = index_file
        self.language = language
        self.regulation = regulation
        self.top_k = top_k
        self.max_steps = max_steps
        generation_settings = get_generation_settings()
        embedding_settings = get_embedding_settings()
        self.model = model or generation_settings.model
        self.embed_model = embed_model or embedding_settings.model
        self.generation_provider = generation_settings.provider
        self.embedding_provider = embedding_settings.provider
        self.max_output_tokens = max_output_tokens
        self.final_answer_reserve = final_answer_reserve
        self.trace_path = trace_path

        self.retrieved_chunks = {}
        self.tool_history = []
        self.model_calls = []
        self.output_tokens_used = 0
        self.prompt_tokens_used = 0
        self.prompt_token_counts_complete = True
        self.steps = 0
        self.started_at = None
        self.run_id = str(uuid4())
        self.action_signatures = set()
        self.consecutive_no_new_evidence = 0
        self.verification = None

    @property
    def verification_token_reserve(self):
        return min(
            self.VERIFICATION_TOKEN_RESERVE,
            max(1, self.max_output_tokens // 4),
        )

    def build_action_prompt(self):
        evidence = [
            {
                "chunk_id": chunk["chunk_id"],
                "regulation": chunk["regulation"],
                "article": chunk["article"],
                "paragraph": chunk["paragraph"],
                "text": chunk["text"],
            }
            for chunk in self.retrieved_chunks.values()
        ]
        return f"""
            You are choosing the next action for a legal-text research workflow.
            Use only the supplied question and evidence. Do not write the final answer now.
            Choose exactly one action and return only a JSON object with "action" and
            "arguments".
            Include every argument required by the selected action, and do not include
            arguments that action does not accept. Keep search queries concise.

            Allowed actions:
            - {{"action":"search","arguments":{{"query":"targeted search question"}}}}
            - {{"action":"get_article","arguments":{{"regulation":"gdpr","article":"33"}}}}
            - {{"action":"follow_reference","arguments":{{"source_chunk_id":"chunk-id","target_article_number":"34"}}}}
            - {{"action":"answer","arguments":{{}}}}

            The program performs an initial search before asking you to choose an action.
            Do not choose "answer" unless the collected evidence supports at least part of
            the question. A partial answer is allowed: if the evidence supports part of
            the question, answer that part and identify the rest as unverified instead of
            using every remaining step. If the evidence is missing or irrelevant, search
            with a different targeted query. For search, omit the regulation to search both
            texts, or use "ai_act" or "gdpr". For get_article, use "ai_act", "gdpr", or
            "both" and numeric article numbers. For definitions or uncertain article
            numbers, use search instead. Do not claim that a search miss proves the legal
            texts have no answer. The program enforces a maximum of {self.max_steps}
            retrieval actions.

            Question:
            {self.question}

            Language: {self.language}
            Regulation filter: {self.regulation or "both"}
            Evidence collected so far:
            {json.dumps(evidence, ensure_ascii=False)}
            """.strip()

    def _parse_action(self, response_text):
        if not isinstance(response_text, str):
            raise TypeError("model action response must be a string")
        try:
            decision = json.loads(response_text)
        except json.JSONDecodeError as exc:
            text = response_text.strip()
            object_start = text.find("{")
            if object_start < 0:
                raise ValueError(
                    f"model action must be valid JSON: {exc.msg}"
                ) from exc
            try:
                decision, _ = json.JSONDecoder().raw_decode(
                    text[object_start:]
                )
            except json.JSONDecodeError as nested_exc:
                raise ValueError(
                    f"model action must be valid JSON: {nested_exc.msg}"
                ) from nested_exc

        if not isinstance(decision, dict):
            raise ValueError("model action must be a JSON object")
        if set(decision) != {"action", "arguments"}:
            raise ValueError("model action must contain action and arguments only")

        action = decision["action"]
        arguments = decision["arguments"]
        if action not in self.ALLOWED_ACTIONS:
            raise ValueError(f"unknown agent action: {action}")
        if not isinstance(arguments, dict):
            raise ValueError("action arguments must be a JSON object")

        required_arguments = {
            "search": {"query"},
            "get_article": {"article"},
            "follow_reference": {"source_chunk_id", "target_article_number"},
            "answer": set(),
        }
        if not required_arguments[action].issubset(arguments):
            raise ValueError(f"missing required arguments for action: {action}")
        if action == "answer" and arguments:
            raise ValueError("answer action does not accept arguments")

        return decision

    def next_action(self):
        remaining = self.max_output_tokens - self.output_tokens_used
        action_token_limit = min(
            256,
            remaining
            - self.final_answer_reserve
            - self.verification_token_reserve,
        )
        if action_token_limit < 1:
            raise RuntimeError("No output-token budget remains for action selection")

        response = self._generate_model_response(
            self.build_action_prompt(),
            max_output_tokens=action_token_limit,
            purpose="action_selection",
            response_format=ACTION_RESPONSE_SCHEMA,
        )
        return self._parse_action(response["answer"])

    def _generate_model_response(
        self,
        prompt,
        max_output_tokens,
        purpose,
        response_format=None,
    ):
        call = {
            "purpose": purpose,
            "max_output_tokens": max_output_tokens,
            "prompt_tokens": None,
            "completion_tokens": None,
        }
        self.model_calls.append(call)
        response = generate_answer(
            prompt,
            model=self.model,
            max_output_tokens=max_output_tokens,
            response_format=response_format,
        )

        completion_tokens = response.get("completion_tokens")
        if (
            not isinstance(completion_tokens, int)
            or isinstance(completion_tokens, bool)
            or completion_tokens < 0
        ):
            raise RuntimeError(
                "Ollama response omitted a valid eval_count; "
                "cannot enforce the output-token budget"
            )
        if completion_tokens > max_output_tokens:
            raise RuntimeError(
                "Ollama response exceeded the requested output-token budget"
            )
        call["completion_tokens"] = completion_tokens
        self.output_tokens_used += completion_tokens

        prompt_tokens = response.get("prompt_tokens")
        if (
            isinstance(prompt_tokens, int)
            and not isinstance(prompt_tokens, bool)
            and prompt_tokens >= 0
        ):
            call["prompt_tokens"] = prompt_tokens
            self.prompt_tokens_used += prompt_tokens
        else:
            self.prompt_token_counts_complete = False

        if completion_tokens > max_output_tokens:
            raise RuntimeError(
                "Ollama generated more tokens than the configured "
                "per-call output-token limit"
            )
        return response

    def _execute_action(self, decision):
        action = decision["action"]
        arguments = decision["arguments"]

        if action == "search":
            requested_regulation = arguments.get("regulation", self.regulation)
            normalized_regulation = _normalize_regulation(requested_regulation)
            result = search(
                query=arguments["query"],
                index_file=self.index_file,
                top_k=self.top_k,
                regulation=(
                    normalized_regulation
                    if normalized_regulation in ("ai_act", "gdpr")
                    else None
                ),
                language=self.language,
                model=self.embed_model,
            )
            chunks = result
        elif action == "get_article":
            article = arguments.get("article")
            if isinstance(article, int) and not isinstance(article, bool):
                article = str(article)

            requested_regulation = arguments.get("regulation", self.regulation)
            target_regulation = _normalize_regulation(requested_regulation)

            article_is_valid = (
                isinstance(article, str)
                and re.fullmatch(r"\d+[a-z]?", article, re.I) is not None
            )
            if target_regulation is None and self.regulation is not None:
                target_regulation = self.regulation
            valid_regulations = {"ai_act", "gdpr", "both"}
            target_regulation_is_valid = (
                isinstance(target_regulation, str)
                and target_regulation in valid_regulations
            )
            if (
                not article_is_valid
                or not target_regulation_is_valid
            ):
                reason = (
                    "get_article needs a numeric article ID and a regulation "
                    "ID; used semantic search as a fallback"
                )
                self.tool_history.append(
                    {
                        "action": "get_article",
                        "arguments": arguments,
                        "new_chunk_ids": [],
                        "status": "fallback_to_search",
                        "error": reason,
                    }
                )
                search_arguments = {
                    "query": " ".join(
                        value
                        for value in (self.question, str(article or ""))
                        if value
                    )
                }
                if target_regulation in ("ai_act", "gdpr"):
                    search_arguments["regulation"] = target_regulation
                return self._execute_action(
                    {"action": "search", "arguments": search_arguments}
                )

            regulations = (
                ["ai_act", "gdpr"]
                if target_regulation == "both"
                else [target_regulation]
            )
            chunks = []
            for regulation in regulations:
                try:
                    chunks.extend(
                        get_article(
                            index_path=self.index_file,
                            article=article,
                            language=arguments.get("language", self.language),
                            regulation=regulation,
                        )
                    )
                except ValueError as exc:
                    if "could not be found" not in str(exc):
                        raise
            result = chunks
        elif action == "follow_reference":
            target_article_number = arguments["target_article_number"]
            if (
                isinstance(target_article_number, int)
                and not isinstance(target_article_number, bool)
            ):
                target_article_number = str(target_article_number)
            result = follow_reference(
                index_path=self.index_file,
                source_chunk_id=arguments["source_chunk_id"],
                target_article_number=target_article_number,
                regulation=arguments.get("regulation"),
                language=arguments.get("language"),
            )
            chunks = result["retrieved_chunks"]
        else:
            return []

        new_chunk_ids = []
        for chunk in chunks:
            chunk_id = chunk["chunk_id"]
            if chunk_id not in self.retrieved_chunks:
                self.retrieved_chunks[chunk_id] = chunk
                new_chunk_ids.append(chunk_id)

        self.tool_history.append(
            {
                "action": action,
                "arguments": arguments,
                "new_chunk_ids": new_chunk_ids,
                "status": "completed",
            }
        )
        return new_chunk_ids

    def build_final_prompt(self, termination_reason=None):
        chunks = list(self.retrieved_chunks.values())
        if not chunks:
            return None

        prompt = build_prompt(self.question, chunks)
        prompt += (
            "\n\nAnswer only the user's exact question, in its language, "
            "using 1-3 concise sentences. Do not list other legal provisions "
            "or repeat the evidence. Cite each legal claim with the retrieved "
            "locations that directly support it. If only part is supported, "
            "answer that part and identify what remains unsupported. Do not "
            "abstain when the retrieved text directly answers the question; "
            "state any conditions or missing facts instead of assuming them."
        )
        if termination_reason in (
            "maximum_tool_calls_reached",
            "output_token_budget_reached",
        ):
            prompt += (
                "\n\nThe relevant answer budget is exhausted. Answer using "
                "the evidence already collected, identify unsupported parts, "
                "and do not include operational budget labels in the answer."
            )
        elif termination_reason == "repeated_retrieval_without_new_evidence":
            prompt += (
                "\n\nBegin your answer with 'Insufficient evidence.' State "
                "what the collected evidence establishes and what remains "
                "unsupported."
            )
        return prompt

    def generate_final_answer(self, termination_reason=None):
        prompt = self.build_final_prompt(termination_reason)
        if prompt is None:
            return None

        remaining = self.max_output_tokens - self.output_tokens_used
        answer_token_limit = remaining - self.verification_token_reserve
        if answer_token_limit < 1:
            return None
        response = self._generate_model_response(
            prompt,
            max_output_tokens=answer_token_limit,
            purpose="final_answer",
        )
        return response["answer"]

    def verify_final_answer(self, answer):
        prompt = build_verification_prompt(
            self.question,
            answer,
            list(self.retrieved_chunks.values()),
        )
        remaining = self.max_output_tokens - self.output_tokens_used
        if remaining < 1:
            raise RuntimeError(
                "No output-token budget remains for answer verification"
            )
        try:
            response = self._generate_model_response(
                prompt,
                max_output_tokens=remaining,
                purpose="verification",
                response_format=verification_response_schema(
                    answer,
                    list(self.retrieved_chunks.values()),
                ),
            )
            return verify_answer(
                answer,
                list(self.retrieved_chunks.values()),
                response["answer"],
            )
        except (KeyError, TypeError, ValueError, RuntimeError, OSError) as exc:
            self.verification = {
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
            }
            raise

    def _finalize_answer(self, answer, completion_status, termination_reason):
        if not answer:
            return (
                completion_status,
                "Output token budget reached before the answer could be "
                "verified. No unverified answer is being presented.",
                termination_reason,
            )
        if _is_explicit_abstention(answer):
            evidence_locations = sorted(
                {
                    (
                        chunk["regulation"],
                        chunk["article"],
                        chunk["paragraph"],
                    )
                    for chunk in self.retrieved_chunks.values()
                }
            )
            if evidence_locations:
                reviewed = "; ".join(
                    f"{regulation} Article {article} paragraph {paragraph}"
                    for regulation, article, paragraph in evidence_locations
                )
                answer = f"{answer.rstrip()}\nEvidence reviewed: {reviewed}."
            answer = f"{answer.rstrip()}\n{self._search_summary()}"
            self.verification = {
                "status": "not_required",
                "reason": "The answer explicitly abstained.",
                "claims": [],
                "citation_errors": [],
            }
            return "insufficient_evidence", answer, "final_answer_abstained"

        self.verification = self.verify_final_answer(answer)
        if self.verification["status"] == "unsupported":
            self.verification["answer"] = (
                f"{self.verification['answer'].rstrip()}\n"
                f"{self._search_summary()}"
            )
        if self.verification["status"] == "verified":
            return completion_status, answer, termination_reason
        if self.verification["status"] == "partially_verified":
            if completion_status in ("step_budget_exceeded", "token_budget_exceeded"):
                return completion_status, self.verification["answer"], termination_reason
            return (
                "partially_answered",
                self.verification["answer"],
                "some_answer_claims_not_verified",
            )
        return (
            "insufficient_evidence",
            self.verification["answer"],
            "answer_not_supported_by_retrieved_evidence",
        )

    def _search_summary(self):
        queries = []
        seen = set()
        for item in self.tool_history:
            query = item.get("arguments", {}).get("query")
            if item.get("action") != "search" or not isinstance(query, str):
                continue
            query = query.strip()
            if not query or query in seen:
                continue
            seen.add(query)
            if len(query) > 120:
                query = f"{query[:117]}..."
            queries.append(query)
        if not queries:
            return "Searches performed: no search query was recorded."
        return "Searches performed: " + " | ".join(queries)

    def _trace_tool_history(self):
        trace_history = []
        for item in self.tool_history:
            arguments = dict(item["arguments"])
            if isinstance(arguments.get("query"), str):
                query = arguments.pop("query")
                arguments["query_sha256"] = hashlib.sha256(
                    query.encode("utf-8")
                ).hexdigest()
            trace_item = {
                "action": item["action"],
                "arguments": arguments,
                "new_chunk_ids": item.get("new_chunk_ids", []),
                "status": item["status"],
            }
            if "error" in item:
                trace_item["error"] = item["error"]
            trace_history.append(trace_item)
        return trace_history

    def _result(self, status, answer, termination_reason):
        chunks = list(self.retrieved_chunks.values())
        citations = [
            {
                "chunk_id": chunk["chunk_id"],
                "regulation": chunk["regulation"],
                "article": chunk["article"],
                "paragraph": chunk["paragraph"],
            }
            for chunk in chunks
        ]
        latency = (
            time.perf_counter() - self.started_at
            if self.started_at is not None
            else 0.0
        )
        result = {
            "question": self.question,
            "answer": answer,
            "status": status,
            "citations": citations,
            "retrieved_chunk_ids": list(self.retrieved_chunks),
            "steps_performed": self.steps,
            "latency_seconds": latency,
            "model": self.model,
            "embed_model": self.embed_model,
            "generation_provider": self.generation_provider,
            "embedding_provider": self.embedding_provider,
            "tool_history": self.tool_history,
            "model_calls": self.model_calls,
            "token_usage": {
                "prompt_tokens": (
                    self.prompt_tokens_used
                    if self.prompt_token_counts_complete
                    else None
                ),
                "completion_tokens": self.output_tokens_used,
                "max_output_tokens": self.max_output_tokens,
            },
            "termination_reason": termination_reason,
        }
        if self.verification is not None:
            result["verification"] = self.verification
        if status == "error":
            result["error"] = termination_reason

        if self.trace_path is not None:
            trace = {
                "run_id": self.run_id,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "question_sha256": hashlib.sha256(
                    self.question.encode("utf-8")
                ).hexdigest(),
                "language": self.language,
                "regulation": self.regulation,
                "model": self.model,
                "embed_model": self.embed_model,
                "generation_provider": self.generation_provider,
                "embedding_provider": self.embedding_provider,
                "top_k": self.top_k,
                "max_steps": self.max_steps,
                "max_output_tokens": self.max_output_tokens,
                "status": status,
                "termination_reason": termination_reason,
                "steps_performed": self.steps,
                "tool_history": self._trace_tool_history(),
                "model_calls": self.model_calls,
                "evidence_chunk_ids": list(self.retrieved_chunks),
                "verification_status": (
                    self.verification["status"]
                    if self.verification is not None
                    else None
                ),
                "token_usage": result["token_usage"],
                "latency_seconds": latency,
                "cost_usd": None,
            }
            append_jsonl_trace(self.trace_path, trace)
        return result

    def _run_loop(self):
        while True:
            if self.steps >= self.max_steps:
                reason = "maximum_tool_calls_reached"
                if not self.retrieved_chunks:
                    return (
                        "step_budget_exceeded",
                        "Max steps reached. No relevant evidence was found.\n"
                        f"{self._search_summary()}",
                        reason,
                    )
                return self._finalize_answer(
                    self.generate_final_answer(reason),
                    "step_budget_exceeded",
                    reason,
                )

            remaining = self.max_output_tokens - self.output_tokens_used
            if self.steps > 0 and remaining <= (
                self.final_answer_reserve + self.verification_token_reserve
            ):
                reason = "output_token_budget_reached"
                if not self.retrieved_chunks:
                    return (
                        "token_budget_exceeded",
                        "Output token budget reached before relevant evidence "
                        f"was found.\n{self._search_summary()}",
                        reason,
                    )
                return self._finalize_answer(
                    self.generate_final_answer(reason),
                    "token_budget_exceeded",
                    reason,
                )

            if self.steps == 0:
                decision = {
                    "action": "search",
                    "arguments": {"query": self.question},
                }
            else:
                decision = self.next_action()
            action = decision["action"]
            if action == "answer":
                self.tool_history.append(
                    {
                        "action": "answer",
                        "arguments": {},
                        "new_chunk_ids": [],
                        "status": "completed",
                    }
                )
                if not self.retrieved_chunks:
                    return (
                        "insufficient_evidence",
                        "Insufficient evidence. Relevant evidence could not "
                        f"be found.\n{self._search_summary()}",
                        "answer_requested_without_evidence",
                    )
                return self._finalize_answer(
                    self.generate_final_answer(),
                    "answered",
                    "decision_maker_chose_answer",
                )

            self.steps += 1
            try:
                new_chunk_ids = self._execute_action(decision)
            except (KeyError, TypeError, ValueError, RuntimeError, OSError) as exc:
                self.tool_history.append(
                    {
                        "action": action,
                        "arguments": decision["arguments"],
                        "new_chunk_ids": [],
                        "status": "error",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                raise

            signature = json.dumps(
                decision,
                ensure_ascii=False,
                sort_keys=True,
            )
            repeated_action = signature in self.action_signatures
            self.action_signatures.add(signature)
            if new_chunk_ids:
                self.consecutive_no_new_evidence = 0
            else:
                self.consecutive_no_new_evidence += 1

            if not new_chunk_ids and (
                repeated_action or self.consecutive_no_new_evidence >= 2
            ):
                reason = "repeated_retrieval_without_new_evidence"
                if not self.retrieved_chunks:
                    answer = (
                        "Insufficient evidence. Relevant evidence could not "
                        f"be found.\n{self._search_summary()}"
                    )
                    return "insufficient_evidence", answer, reason
                else:
                    answer = self.generate_final_answer(reason)
                    return self._finalize_answer(
                        answer,
                        "answered",
                        reason,
                    )

    def run(self):
        self.started_at = time.perf_counter()
        try:
            status, answer, termination_reason = self._run_loop()
        except (KeyError, TypeError, ValueError, RuntimeError, OSError) as exc:
            status = "error"
            answer = None
            termination_reason = f"{type(exc).__name__}: {exc}"
        return self._result(status, answer, termination_reason)
