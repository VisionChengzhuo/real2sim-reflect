"""Protocol adapters for PEAR's native verl trainer and simulator clients."""

import asyncio

from pear.agent_loop.agent_loop import PearAgentLoop
from pear.agent_loop.episode import EndReason
from pear.agent_loop.tool_parser import JsonBlockToolParser, NoToolCall
from pear.envs.tool import EnvironmentTool
from verl.experimental.agent_loop.tool_agent_loop import AgentState
from verl.experimental.agent_loop.tool_parser import FunctionCall, ToolParser

from .io import check, encoded
from .labels import EOS
from .protocol import PROMPT, packet, parse


@ToolParser.register("reflect_control")
class ControlParser(JsonBlockToolParser):
    """Allow exactly one student JSON response. Only the 7-DoF action goes to PEAR."""

    def __init__(self, tokenizer):
        super().__init__(tokenizer)
        self.outputs = []

    async def parse(self, responses_ids, tools):
        text = await asyncio.to_thread(self.tokenizer.decode, responses_ids)
        answer = text.strip().removesuffix(EOS).strip()
        try:
            check(len(tools) == 1, "one manipulation environment required")
            decoded = parse(answer)
        except (ValueError, RecursionError) as error:
            raise NoToolCall("invalid control response", text, answer) from error
        self.outputs.append((decoded, len(responses_ids)))
        call = FunctionCall(name=tools[0].function.name, arguments=encoded(decoded["action"]))
        return text, [call]


class ControlTool(EnvironmentTool):
    """Keep PEAR's tool lifecycle, action checks and server pool. Project student fields only."""

    def system_prompt(self, result):
        return PROMPT

    @staticmethod
    def _observation(result):
        if result.get("done") or result["images"] is None:
            return None
        # PEAR already carries earlier turns and camera pairs with their original token masks.
        item = packet(result["instruction"], [], result)
        content = []
        outcome = result["outcome"]
        if outcome is not None:
            check(outcome in ("timeout", "reached", "stopped"), "invalid continuing outcome")
            outcome = "stopped" if outcome == "timeout" else outcome
            content.append({"type": "text", "text": f"Previous outcome: {outcome}\n"})
        parts = item["messages"][1]["content"].split("<image>")
        for i, text in enumerate(parts):
            if text:
                content.append({"type": "text", "text": text})
            if i < len(item["images"]):
                content.append({"type": "image", "image": item["images"][i]})
        return content


class ControlLoop(PearAgentLoop):
    """The native PEAR agent loop with bounded turns and a terminal, execution-checked reward."""

    async def _handle_pending_state(self, agent_data, sampling_params):
        check(isinstance(self.tool_parser, ControlParser), "wrong PEAR action parser")
        self.tool_parser.outputs.clear()
        return await super()._handle_pending_state(agent_data, sampling_params)

    async def _resume_generating(self, agent_data, message):
        suite = self.episode.env_args["suite"]
        if self.episode.num_chunks >= (32 if suite == "libero_10" else 20):
            self.end_reason = EndReason.BUDGET
            return AgentState.TERMINATED
        return await super()._resume_generating(agent_data, message)

    async def run(self, sampling_params, **kwargs):
        output = await super().run(sampling_params, **kwargs)
        executed = self.episode.num_chunks
        parsed = self.tool_parser.outputs[:executed]
        check(len(parsed) == executed, "lost decision")
        active = sum(bool(row["reflection"]) for row, _ in parsed)
        verified = bool(
            self.episode.success
            and self.episode.done
            and executed
            and len(self.episode.actions) >= executed
            and self.episode.chunk_rewards[-1] > 0
        )
        # Charge for excess reflection frequency and very long turns, preserving the terminal signal.
        excess = max(0.0, active / max(executed, 1) - 0.30)
        long = sum(n > 160 for _, n in parsed) / max(executed, 1)
        output.reward_score = float(verified) - 0.10 * excess - 0.05 * long
        output.extra_fields["reward_extra_info"].update(
            verified=float(verified), reflections=float(active), long_fraction=long
        )
        return output
