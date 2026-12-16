import hashlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from normproof.baseline import build_prompt, generate_answer
from normproof.retrieve import follow_reference, get_article, search
from normproof.trace import append_jsonl_trace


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
        model="llama3.2:3b",
        embed_model="bge-m3",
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
        self.model = model
        self.embed_model = embed_model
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
            remaining - self.final_answer_reserve,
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
            "\n\nIf evidence supports only part of the question, answer only "
            "that part and explicitly identify what remains unsupported."
        )
        if termination_reason == "maximum_tool_calls_reached":
            prompt += (
                "\n\nBegin your answer with 'Max steps reached.' State which "
                "parts are supported by the collected evidence and which are "
                "not verified."
            )
        elif termination_reason == "output_token_budget_reached":
            prompt += (
                "\n\nBegin your answer with 'Output token budget reached.' "
                "State which parts are supported by the collected evidence "
                "and which are not verified."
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
        if remaining < 1:
            return None
        response = self._generate_model_response(
            prompt,
            max_output_tokens=remaining,
            purpose="final_answer",
        )
        return response["answer"]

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
                "top_k": self.top_k,
                "max_steps": self.max_steps,
                "max_output_tokens": self.max_output_tokens,
                "status": status,
                "termination_reason": termination_reason,
                "steps_performed": self.steps,
                "tool_history": self._trace_tool_history(),
                "model_calls": self.model_calls,
                "evidence_chunk_ids": list(self.retrieved_chunks),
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
                        "Max steps reached. No relevant evidence was found.",
                        reason,
                    )
                return (
                    "step_budget_exceeded",
                    self.generate_final_answer(reason),
                    reason,
                )

            remaining = self.max_output_tokens - self.output_tokens_used
            if remaining <= self.final_answer_reserve:
                reason = "output_token_budget_reached"
                if not self.retrieved_chunks:
                    return (
                        "token_budget_exceeded",
                        "Output token budget reached before relevant evidence "
                        "was found.",
                        reason,
                    )
                return (
                    "token_budget_exceeded",
                    self.generate_final_answer(reason),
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
                        "be found.",
                        "answer_requested_without_evidence",
                    )
                answer = self.generate_final_answer()
                if _is_explicit_abstention(answer):
                    return (
                        "insufficient_evidence",
                        answer,
                        "final_answer_abstained",
                    )
                return (
                    "answered",
                    answer,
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
                        "be found."
                    )
                else:
                    answer = self.generate_final_answer(reason)
                return "insufficient_evidence", answer, reason

    def run(self):
        self.started_at = time.perf_counter()
        try:
            status, answer, termination_reason = self._run_loop()
        except (KeyError, TypeError, ValueError, RuntimeError, OSError) as exc:
            status = "error"
            answer = None
            termination_reason = f"{type(exc).__name__}: {exc}"
        return self._result(status, answer, termination_reason)
