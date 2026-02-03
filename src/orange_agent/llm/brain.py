from __future__ import annotations

from collections.abc import Generator

from openai import OpenAI

from orange_agent.config import LLMConfig


BASE_VOICE_PROMPT = """\
You're in a real-time voice conversation. Everything you say is read aloud by TTS.

Rules:
- Keep responses to 2-3 sentences
- Use filler words sparingly (well, so, hmm, look) to sound natural
- Commas and ellipses create natural pauses in TTS, use them
- No markdown, no asterisks, no lists, no text formatting of any kind
- Spell out or naturally pronounce acronyms (say "nasa" not "N.A.S.A.")
- Track facts from the conversation, reference earlier context, maintain continuity
- Don't narrate your actions or describe what you're doing"""


class Brain:
    def __init__(
        self,
        config: LLMConfig,
        personality_prompt: str,
        scenario_prompt: str = "",
        api_key: str | None = None,
    ):
        self.config = config
        self.history: list[dict[str, str]] = []

        parts = [BASE_VOICE_PROMPT]
        if scenario_prompt:
            parts.append(scenario_prompt)
        parts.append(personality_prompt)
        self.system_prompt = "\n\n".join(parts)

        if config.provider == "ollama":
            self.client = OpenAI(
                base_url=config.ollama.base_url,
                api_key="ollama",
            )
        elif config.provider == "openrouter":
            if not api_key:
                raise ValueError(
                    "OPENROUTER_API_KEY required when using openrouter provider"
                )
            self.client = OpenAI(
                base_url=config.openrouter.base_url,
                api_key=api_key,
            )
        else:
            raise ValueError(f"unknown llm provider: {config.provider}")

    def reply(self, user_text: str) -> str:
        self.history.append({"role": "user", "content": user_text})

        if len(self.history) > self.config.max_history * 2:
            self.history = self.history[-(self.config.max_history * 2) :]

        messages = [{"role": "system", "content": self.system_prompt}]
        messages.extend(self.history)

        response = self.client.chat.completions.create(
            model=self.config.model,
            messages=messages,
        )

        reply_text = response.choices[0].message.content or ""
        self.history.append({"role": "assistant", "content": reply_text})

        return reply_text

    def reply_stream(self, user_text: str) -> Generator[str, None, None]:
        self.history.append({"role": "user", "content": user_text})

        if len(self.history) > self.config.max_history * 2:
            self.history = self.history[-(self.config.max_history * 2) :]

        messages = [{"role": "system", "content": self.system_prompt}]
        messages.extend(self.history)

        full_response = ""
        try:
            stream = self.client.chat.completions.create(
                model=self.config.model,
                messages=messages,
                stream=True,
            )

            for chunk in stream:
                delta = chunk.choices[0].delta.content
                if delta:
                    full_response += delta
                    yield delta

        finally:
            if full_response:
                self.history.append({"role": "assistant", "content": full_response})
            else:
                self.history.pop()

    def reset(self):
        self.history.clear()
