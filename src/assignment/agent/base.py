"""The domain-independent ReAct loop shared by both agents.

Part 1 completes the generic loop here; the two subclasses in this package
supply only their own tools and tool executors.
"""

from __future__ import annotations

from copy import deepcopy
import json
import logging
import math
import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from openai import OpenAI

from assignment.env import Environment
from assignment.agent.tools import INVOKE_SKILL_TOOL

load_dotenv()
logger = logging.getLogger(__name__)

DEFAULT_COMPACTION_KEEP_RECENT_STEPS = 1
DEFAULT_COMPACTION_MAX_TOKENS = 1_200
MAX_OBSERVATION_CHARS = 10_000

# TODO(Part 2): Write instructions that make the model produce concise working
# memory for a software agent. The prompt should preserve concrete progress,
# failures, test results, constraints, and next steps without copying raw output.
COMPACTION_SYSTEM_PROMPT = """\
You compress an agent's prior transcript into concise factual working memory.

Write plain text only — no roleplay, no preamble, no markdown headings unless \
they help scannability. Do not paste large raw command output or file contents; \
capture outcomes in short form.

Your summary must preserve, when present in the transcript:
- the objective and any explicit constraints
- files touched or inspected and meaningful edits
- commands run and their concrete results (exit codes, key lines)
- tests run and pass/fail outcomes
- approaches that failed and why
- current blockers
- the recommended next action

Omit redundant reasoning and duplicate observations. Keep the summary as short \
as possible while remaining actionable for continuing the task.\
"""

WORKING_MEMORY_TAG = "working_memory"


class StepLimitError(Exception):
    """Raised when an agent exhausts its model-call budget."""


def format_tool_output(output: dict[str, Any]) -> str:
    """Format a terminal result as a compact, tagged model observation."""

    elements: list[str] = []
    for key in sorted(output):
        value = output[key]
        if isinstance(value, str) and len(value) > MAX_OBSERVATION_CHARS:
            # Leave room for the elision notice so the formatted value itself,
            # not just its retained source slices, stays below the limit.
            retained_at_each_end = 4_900
            omitted = len(value) - (2 * retained_at_each_end)
            value = (
                f"{value[:retained_at_each_end]}\n"
                f"[{omitted} characters elided; read a narrower range]\n"
                f"{value[-retained_at_each_end:]}"
            )
        elements.append(f"<{key}>{value}</{key}>")
    return "\n".join(elements)


def rough_message_tokens(messages: list[dict[str, Any]]) -> int:
    """Estimate prompt tokens without a provider-specific tokenizer."""

    serialized = json.dumps(messages, ensure_ascii=False, separators=(",", ":"))
    return max(1, math.ceil(len(serialized) / 4))


def _message_step_boundaries(messages: list[dict[str, Any]]) -> list[tuple[int, int]]:
    """Return [start, end) slice indices for each assistant turn."""

    boundaries: list[tuple[int, int]] = []
    index = 0
    while index < len(messages):
        message = messages[index]
        if message.get("role") != "assistant":
            index += 1
            continue

        start = index
        index += 1
        tool_call_ids = {
            call.get("id")
            for call in message.get("tool_calls") or []
            if isinstance(call, dict) and call.get("id")
        }
        while index < len(messages) and messages[index].get("role") == "tool":
            tool_message = messages[index]
            if tool_call_ids and tool_message.get("tool_call_id") not in tool_call_ids:
                break
            index += 1
        boundaries.append((start, index))

    return boundaries


def _partition_messages_for_compaction(
    messages: list[dict[str, Any]], keep_recent_steps: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split transcript into summarizable prefix and recent assistant steps."""

    boundaries = _message_step_boundaries(messages)
    if len(boundaries) <= keep_recent_steps:
        return messages[:], []

    split_at = boundaries[-keep_recent_steps][0]
    return messages[:split_at], messages[split_at:]


def _extract_compaction_summary(compaction_response: Any) -> str:
    """Pull plain-text working memory from a compaction completion."""

    choices = getattr(compaction_response, "choices", None) or []
    if not choices:
        return ""
    message = choices[0].message
    content = getattr(message, "content", None)
    if isinstance(content, str) and content.strip():
        return content.strip()

    dumped = message.model_dump(mode="json") if hasattr(message, "model_dump") else {}
    fallback = dumped.get("content")
    return fallback.strip() if isinstance(fallback, str) else ""


def _parse_skill_frontmatter(content: str, skill_file: Path) -> dict[str, Any]:
    """Return the YAML frontmatter that opens a SKILL.md file."""

    if not content.startswith("---"):
        raise ValueError(f"Skill has no YAML frontmatter: {skill_file}")

    parts = content.split("---", 2)
    if len(parts) < 3:
        raise ValueError(f"Skill frontmatter is not closed: {skill_file}")

    try:
        frontmatter = yaml.safe_load(parts[1])
    except yaml.YAMLError as exc:
        raise ValueError(f"Skill frontmatter is not valid YAML: {skill_file}") from exc

    if not isinstance(frontmatter, dict):
        raise ValueError(f"Skill frontmatter must be a mapping: {skill_file}")

    return frontmatter


class Agent:
    """Base class for a ReAct agent with pluggable tools."""

    def __init__(
        self,
        environment: Environment,
        model: str | None = None,
        logs_save_path: str | None = None,
        step_limit: int = 100,
        skills_path: str | None = None,
        auto_stop_environment: bool = True,
        compact_threshold_tokens: int | None = None,
        compaction_keep_recent_steps: int = DEFAULT_COMPACTION_KEEP_RECENT_STEPS,
        compaction_max_tokens: int = DEFAULT_COMPACTION_MAX_TOKENS,
    ):
        self.env = environment
        self.model = model or os.environ.get("OPENAI_MODEL")
        if not self.model:
            raise RuntimeError("OPENAI_MODEL is not set.")

        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is not set.")
        base_url = os.environ.get("OPENAI_BASE_URL")
        if not base_url:
            raise RuntimeError("OPENAI_BASE_URL is not set.")
        try:
            max_retries = int(os.environ.get("OPENAI_MAX_RETRIES", "5"))
        except ValueError as exc:
            raise RuntimeError("OPENAI_MAX_RETRIES must be an integer.") from exc
        if max_retries < 0:
            raise RuntimeError("OPENAI_MAX_RETRIES must be non-negative.")

        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            max_retries=max_retries,
        )

        self.logs_save_path = logs_save_path
        self.step_limit = step_limit
        self.auto_stop_environment = auto_stop_environment
        if compact_threshold_tokens is not None and compact_threshold_tokens <= 0:
            raise ValueError("compact_threshold_tokens must be positive or None")
        if (
            compaction_keep_recent_steps is not None
            and compaction_keep_recent_steps < 1
        ):
            raise ValueError("compaction_keep_recent_steps must be at least 1")
        if compaction_max_tokens is not None and compaction_max_tokens < 1:
            raise ValueError("compaction_max_tokens must be positive")
        # A None threshold turns compaction off. The other two settings then
        # describe a compaction that never happens, so fall back to the
        # defaults rather than leaving a None for later code to trip over.
        self.compact_threshold_tokens = compact_threshold_tokens
        self.compaction_keep_recent_steps = (
            DEFAULT_COMPACTION_KEEP_RECENT_STEPS
            if compaction_keep_recent_steps is None
            else compaction_keep_recent_steps
        )
        self.compaction_max_tokens = (
            DEFAULT_COMPACTION_MAX_TOKENS
            if compaction_max_tokens is None
            else compaction_max_tokens
        )

        # Each agent supplies its own opening messages: the standing
        # instructions, and the task statement that starts the run.
        self.system_prompt: str = ""
        self.task_prompt: str = ""

        self.api_prompts: list[list[dict[str, Any]]] = []
        self.api_responses: list[dict[str, Any]] = []
        self.compaction_events: list[dict[str, Any]] = []
        self.tools: list[dict[str, Any]] = []
        self.finished = False
        self.steps_taken = 0

        # Conversation after the fixed system/task messages: assistant actions
        # and the tool observations that answer them.
        self.messages: list[dict[str, Any]] = []

        self.skills_path = Path(skills_path) if skills_path is not None else None
        self.skills: dict[str, dict[str, str]] = (
            self.load_skills(self.skills_path) if self.skills_path is not None else {}
        )

        if self.skills:
            self.tools.append(INVOKE_SKILL_TOOL)

    def load_skills(self, skills_path: Path) -> dict[str, dict[str, str]]:
        """Load the skill folders exposed to this agent."""

        if not skills_path.exists():
            raise ValueError(f"skills_path does not exist: {skills_path}")
        if not skills_path.is_dir():
            raise ValueError(f"skills_path is not a directory: {skills_path}")

        skills: dict[str, dict[str, str]] = {}
        for child in sorted(skills_path.iterdir()):
            if not child.is_dir():
                continue

            skill_file = child / "SKILL.md"
            if not skill_file.is_file():
                raise ValueError(f"Skill directory has no SKILL.md: {child}")

            content = skill_file.read_text()
            frontmatter = _parse_skill_frontmatter(content, skill_file)
            name = frontmatter.get("name")
            description = frontmatter.get("description")

            if not isinstance(name, str) or not name.strip():
                raise ValueError(f"Skill frontmatter needs a name: {skill_file}")
            if not isinstance(description, str) or not description.strip():
                raise ValueError(
                    f"Skill frontmatter needs a description: {skill_file}"
                )
            if name in skills:
                raise ValueError(f"Duplicate skill name: {name}")

            skills[name] = {
                "metadata": f"name: {name}\ndescription: {description}",
                "content": content,
            }

        return skills

    def query_language_model(self) -> dict[str, Any]:
        """Send one tool-enabled Chat Completions request and normalize it."""

        messages = self.build_prompt()
        self.api_prompts.append(deepcopy(messages))
        step_number = self.steps_taken + 1
        print(
            f"[agent] step {step_number}/{self.step_limit}: requesting action",
            flush=True,
        )
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=self.tools,
                reasoning_effort="medium",
                max_completion_tokens=4096,
            )
        except Exception as exc:
            print(
                f"[agent] step {step_number}: model request failed after retries "
                f"({type(exc).__name__}: {exc})",
                flush=True,
            )
            raise
        self.api_responses.append(response.model_dump(mode="json"))
        self.steps_taken += 1
        message = self.process_response(response)
        tool_names = [
            call.get("function", {}).get("name", "unknown")
            for call in message.get("tool_calls", [])
            if isinstance(call, dict)
        ]
        if tool_names:
            print(
                f"[agent] step {step_number}: tool call(s): {', '.join(tool_names)}",
                flush=True,
            )
        else:
            print(
                f"[agent] step {step_number}: response contained no parsed tool call; "
                "the loop should preserve the response and continue",
                flush=True,
            )
        return message

    def process_response(self, response: Any) -> dict[str, Any]:
        """Return relevant parts of the language model's response."""

        return response.choices[0].message.model_dump(exclude_none=True)

    def build_prompt(self) -> list[dict[str, Any]]:
        """Build the message sequence sent to the language model."""

        # Standing instructions first, then the task, then everything the agent
        # has done and observed so far. Subclasses only fill the two prompts and
        # append to `self.messages`, so this stays domain-agnostic.
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": self.task_prompt},
            *self.messages,
        ]

    def estimate_active_prompt_tokens(self) -> int:
        """Estimate the next prompt, calibrated by the provider's latest usage."""

        current_prompt = self.build_prompt()
        rough_current = rough_message_tokens(current_prompt)
        if not self.api_prompts or not self.api_responses:
            return rough_current

        usage = self.api_responses[-1].get("usage") or {}
        actual_previous = usage.get("prompt_tokens")
        if not isinstance(actual_previous, int):
            return rough_current

        rough_previous = rough_message_tokens(self.api_prompts[-1])
        added_since_previous_request = max(0, rough_current - rough_previous)
        return actual_previous + added_since_previous_request

    @property
    def compaction_enabled(self) -> bool:
        """Whether this agent compacts its context at all."""

        return self.compact_threshold_tokens is not None

    def compact_context(self):
        """Replace parts of prompt with model-generated working memory. Changes the
        content that `build_prompt` emits."""

        prefix_messages, recent_messages = _partition_messages_for_compaction(
            self.messages, self.compaction_keep_recent_steps
        )
        if not prefix_messages:
            compaction_prompt: list[dict[str, Any]] = []
        else:
            prefix_transcript = json.dumps(
                prefix_messages, ensure_ascii=False, indent=2, default=str
            )
            compaction_prompt = [
                {"role": "system", "content": COMPACTION_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"<task>\n{self.task_prompt}\n</task>\n\n"
                        f"<transcript_to_summarize>\n{prefix_transcript}\n"
                        "</transcript_to_summarize>"
                    ),
                },
            ]

        ### Do not modify this section ###
        compaction_response = self.client.chat.completions.create(
            model=self.model,
            messages=compaction_prompt,
            reasoning_effort="medium",
            max_completion_tokens=self.compaction_max_tokens,
        )
        ##################################

        # Use `compaction_response` to update what `build_prompt` emits, but
        # DO NOT modify the object itself. Let the method return it unchanged.
        summary = _extract_compaction_summary(compaction_response)
        if summary and prefix_messages:
            working_memory = {
                "role": "user",
                "content": f"<{WORKING_MEMORY_TAG}>\n{summary}\n</{WORKING_MEMORY_TAG}>",
            }
            self.messages = [working_memory, *recent_messages]

        ### Do not modify this section ###
        return compaction_prompt, compaction_response.model_dump(mode="json")
        ##################################

    def maybe_compact_context(self) -> bool:
        """Compact before the next action request when the threshold is reached."""

        if not self.compaction_enabled:
            return False

        # Context too short to compact yet
        if self.estimate_active_prompt_tokens() < self.compact_threshold_tokens:
            return False

        prompt_before = deepcopy(self.build_prompt())

        # Not enough steps (each assistant turn corresponds to a step) to force
        # compaction yet
        if (
            len([m for m in prompt_before if m.get("role") == "assistant"])
            <= self.compaction_keep_recent_steps
        ):
            return False

        compaction_prompt, compaction_response = self.compact_context()
        prompt_after = deepcopy(self.build_prompt())
        self.compaction_events.append(
            {
                "step": self.steps_taken,
                "estimated_tokens_before": rough_message_tokens(prompt_before),
                "estimated_tokens_after": rough_message_tokens(prompt_after),
                "active_prompt_before": deepcopy(prompt_before),
                "compaction_prompt": compaction_prompt,
                "compaction_response": compaction_response,
            }
        )
        return True

    def run(self) -> None:
        """Run ReAct steps, always saving the trajectory and stopping Modal."""

        try:
            while not self.finished:
                if self.steps_taken >= self.step_limit:
                    raise StepLimitError(
                        f"Step limit of {self.step_limit} model calls reached."
                    )

                self.maybe_compact_context()
                message = self.query_language_model()
                self.messages.append(message)

                tool_calls = message.get("tool_calls") or []
                if not tool_calls:
                    # A text-only reply is still part of the history; the agent
                    # gets another turn to act on it.
                    continue

                self.messages.extend(self.execute_tool_calls(tool_calls))
        finally:
            # This block is provided infrastructure. Do not modify it: a
            # trajectory is required even when a run fails.
            if self.logs_save_path:
                path = Path(self.logs_save_path)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(
                    json.dumps(
                        {
                            "prompts": self.api_prompts,
                            "responses": self.api_responses,
                            "compactions": self.compaction_events,
                        },
                        indent=2,
                    )
                )
            if self.auto_stop_environment:
                stop = getattr(self.env, "stop", None)
                if callable(stop):
                    stop()

    def execute_tool_calls(
        self, tool_calls: list[dict[str, Any]]
    ) -> list[dict[str, str]]:
        """Execute domain-specific calls and return linked tool observations."""

        # You do not need to implement anything here. This method is
        # domain-specific and implemented by the relevant subclasses
        raise NotImplementedError
