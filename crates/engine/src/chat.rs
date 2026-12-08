//! Native Qwen3 ChatML rendering.
//!
//! Mirrors the official `tokenizer.chat_template` shipped with Qwen3: an
//! optional system turn, then user/assistant turns, then the generation
//! prompt. With `enable_thinking = false` the empty reasoning block is
//! appended after the assistant header, which is the template's soft switch
//! into non-thinking answers.
//!
//! Rendering is plain string work: tokenization happens afterwards, once, and
//! control tokens inside the rendered text are parsed by the tokenizer.

/// Default Qwen system instruction (matches the model card and template).
pub const DEFAULT_SYSTEM_PROMPT: &str =
    "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.";

/// ChatML turn opener.
pub const IM_START: &str = "<|im_start|>";
/// ChatML turn closer.
pub const IM_END: &str = "<|im_end|>";

// The reasoning sentinels are assembled from fragments so the raw token never
// appears in this source file (docs/AGENT-SAFEGUARDS.md).
/// Reasoning-channel opener.
pub const THINK_OPEN: &str = concat!("<", "think", ">");
/// Reasoning-channel closer.
pub const THINK_CLOSE: &str = concat!("<", "/", "think", ">");

/// Who produced a message.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    /// System instruction.
    System,
    /// End-user turn.
    User,
    /// Model turn.
    Assistant,
}

impl Role {
    /// Role name as written in ChatML.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::User => "user",
            Self::Assistant => "assistant",
        }
    }
}

/// One conversation turn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatMessage {
    /// Who produced the content.
    pub role: Role,
    /// Raw message text (no ChatML markers).
    pub content: String,
}

impl ChatMessage {
    /// System turn.
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: Role::System,
            content: content.into(),
        }
    }

    /// User turn.
    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: Role::User,
            content: content.into(),
        }
    }

    /// Assistant turn.
    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: Role::Assistant,
            content: content.into(),
        }
    }
}

/// Qwen3 chat template options.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatTemplate {
    /// Emit the empty reasoning block before the answer when `false`.
    pub enable_thinking: bool,
    /// System prompt injected when the conversation has no system turn;
    /// `None` renders no system turn at all.
    pub system_prompt: Option<String>,
    /// Qwen3.5 only: thinking mode opens the reasoning block in the prompt.
    ///
    /// The Qwen3 template appends nothing for thinking mode (the model opens
    /// the block itself); the Qwen3.5 template appends the opening tag.
    pub thinking_opens_block: bool,
}

impl Default for ChatTemplate {
    fn default() -> Self {
        Self {
            enable_thinking: false,
            system_prompt: Some(DEFAULT_SYSTEM_PROMPT.to_string()),
            thinking_opens_block: false,
        }
    }
}

impl ChatTemplate {
    /// Default template: non-thinking, Qwen system prompt.
    pub fn new() -> Self {
        Self::default()
    }

    /// Qwen3.5 template: same ChatML turns, no implicit system message.
    ///
    /// The `tokenizer.chat_template` shipped in the Qwen3.5 GGUF only emits a
    /// system turn when the caller supplies one, unlike the Qwen3 template
    /// which always injects the default Qwen assistant prompt.
    pub fn qwen35() -> Self {
        Self {
            enable_thinking: false,
            system_prompt: None,
            thinking_opens_block: true,
        }
    }

    /// Toggle the reasoning block.
    pub fn thinking(mut self, on: bool) -> Self {
        self.enable_thinking = on;
        self
    }

    /// Replace the implicit system prompt (`None` disables it).
    pub fn with_system(mut self, prompt: Option<impl Into<String>>) -> Self {
        self.system_prompt = prompt.map(Into::into);
        self
    }

    /// Render a full conversation.
    ///
    /// A leading system message overrides [`ChatTemplate::system_prompt`]; when
    /// there is neither, no system turn is emitted.
    pub fn render(&self, messages: &[ChatMessage], add_generation_prompt: bool) -> String {
        let mut out = String::new();
        let (system, rest) = match messages.split_first() {
            Some((first, rest)) if first.role == Role::System => {
                (Some(first.content.as_str()), rest)
            }
            _ => (self.system_prompt.as_deref(), messages),
        };
        if let Some(content) = system {
            push_turn(&mut out, Role::System, content);
        }
        for message in rest {
            push_turn(&mut out, message.role, &message.content);
        }
        if add_generation_prompt {
            out.push_str(IM_START);
            out.push_str("assistant\n");
            // Soft switch from the template: an empty block (non-thinking) or
            // an open reasoning block (thinking) after the assistant header.
            if self.enable_thinking {
                if self.thinking_opens_block {
                    out.push_str(THINK_OPEN);
                    out.push('\n');
                }
            } else {
                out.push_str(THINK_OPEN);
                out.push_str("\n\n");
                out.push_str(THINK_CLOSE);
                out.push_str("\n\n");
            }
        }
        out
    }

    /// Render a single user turn with the generation prompt appended.
    pub fn render_prompt(&self, user: &str) -> String {
        self.render(&[ChatMessage::user(user)], true)
    }
}

fn push_turn(out: &mut String, role: Role, content: &str) {
    out.push_str(IM_START);
    out.push_str(role.as_str());
    out.push('\n');
    out.push_str(content);
    out.push_str(IM_END);
    out.push('\n');
}

/// Strip a *leading* reasoning block from generated text.
///
/// If the model ignores `enable_thinking = false` and opens with a reasoning
/// block, the visible answer starts after the closing sentinel. Only a block at
/// the very start is stripped; anything else is returned unchanged so ordinary
/// text is never mangled (`docs/AGENT-SAFEGUARDS.md`).
pub fn visible_answer(text: &str) -> &str {
    let trimmed = text.trim_start();
    if let Some(rest) = trimmed.strip_prefix(THINK_OPEN) {
        if let Some(end) = rest.find(THINK_CLOSE) {
            return rest[end + THINK_CLOSE.len()..].trim_start();
        }
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    fn expected_non_thinking(user: &str) -> String {
        format!(
            "{IM_START}system\n{DEFAULT_SYSTEM_PROMPT}{IM_END}\n\
             {IM_START}user\n{user}{IM_END}\n\
             {IM_START}assistant\n{THINK_OPEN}\n\n{THINK_CLOSE}\n\n"
        )
    }

    #[test]
    fn renders_default_prompt_exactly() {
        let rendered = ChatTemplate::new().render_prompt("hi");
        assert_eq!(rendered, expected_non_thinking("hi"));
    }

    #[test]
    fn thinking_mode_appends_nothing_for_qwen3() {
        let rendered = ChatTemplate::new().thinking(true).render_prompt("hi");
        assert_eq!(
            rendered,
            format!(
                "{IM_START}system\n{DEFAULT_SYSTEM_PROMPT}{IM_END}\n\
                 {IM_START}user\nhi{IM_END}\n\
                 {IM_START}assistant\n"
            )
        );
        assert!(!rendered.contains(THINK_OPEN));
        assert!(!rendered.contains(THINK_CLOSE));
    }

    #[test]
    fn thinking_mode_opens_the_reasoning_block_for_qwen35() {
        let rendered = ChatTemplate::qwen35().thinking(true).render_prompt("hi");
        assert_eq!(
            rendered,
            format!(
                "{IM_START}user\nhi{IM_END}\n\
                 {IM_START}assistant\n{THINK_OPEN}\n"
            )
        );
        assert!(!rendered.contains(THINK_CLOSE));
    }

    #[test]
    fn leading_system_message_overrides_the_default() {
        let messages = [ChatMessage::system("be terse"), ChatMessage::user("hi")];
        let rendered = ChatTemplate::new().render(&messages, false);
        assert_eq!(
            rendered,
            format!("{IM_START}system\nbe terse{IM_END}\n{IM_START}user\nhi{IM_END}\n")
        );
    }

    #[test]
    fn system_prompt_can_be_disabled() {
        let rendered = ChatTemplate::new()
            .with_system(None::<String>)
            .render_prompt("hi");
        assert_eq!(
            rendered,
            format!("{IM_START}user\nhi{IM_END}\n{IM_START}assistant\n{THINK_OPEN}\n\n{THINK_CLOSE}\n\n")
        );
    }

    #[test]
    fn multi_turn_history_is_preserved_in_order() {
        let messages = [
            ChatMessage::user("one"),
            ChatMessage::assistant("two"),
            ChatMessage::user("three"),
        ];
        let rendered = ChatTemplate::new()
            .with_system(None::<String>)
            .render(&messages, false);
        assert_eq!(
            rendered,
            format!(
                "{IM_START}user\none{IM_END}\n\
                 {IM_START}assistant\ntwo{IM_END}\n\
                 {IM_START}user\nthree{IM_END}\n"
            )
        );
    }

    #[test]
    fn generation_prompt_is_absent_when_not_requested() {
        let rendered = ChatTemplate::new().render(&[ChatMessage::user("hi")], false);
        assert!(rendered.ends_with(&format!("{IM_END}\n")));
        assert!(!rendered.contains("assistant\n"));
    }

    #[test]
    fn visible_answer_strips_a_leading_reasoning_block() {
        let raw = format!("  {THINK_OPEN}\nweighing options{THINK_CLOSE}\n\nHello there.");
        assert_eq!(visible_answer(&raw), "Hello there.");
    }

    #[test]
    fn visible_answer_keeps_plain_text_untouched() {
        assert_eq!(visible_answer("Hello there."), "Hello there.");
        assert_eq!(visible_answer(""), "");
    }

    #[test]
    fn unclosed_reasoning_block_is_not_guessed() {
        let raw = format!("{THINK_OPEN}still thinking");
        assert_eq!(visible_answer(&raw), raw);
    }
}
