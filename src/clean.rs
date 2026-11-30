//! Post-transcription text cleanup: Whisper hallucination filtering and
//! standalone vocal filler removal.
//!
//! Runs locally in microseconds on every transcribed part before optional LLM
//! polish and pasting. The unmodified provider text is still kept as `raw_text`
//! in history.

use crate::config::Cleanup;
use crate::stt::Transcript;

/// Unconditional Whisper silence/subtitle artifacts (matched only when they
/// make up the entire part after trimming punctuation).
const ARTIFACT_PHRASES: &[&str] = &[
    "thank you for watching",
    "thanks for watching",
    "thank you for listening",
    "thanks for listening",
    "please subscribe",
    "like and subscribe",
    "don't forget to subscribe",
    "subscribe to my channel",
    "subtitles by",
    "captions by",
    "amara.org",
    "translated by",
    "transcribed by",
    "mbc news",
    "اشترك في القناة",
    "لا تنسى الاشتراك",
    "شكرا للمشاهدة",
    "شكراً للمشاهدة",
    "شكرا على المشاهدة",
    "شكراً على المشاهدة",
    "ترجمة نانسي قنقر",
    "الترجمة",
];

/// Short phrases Whisper commonly invents on quiet noise, dropped *only* when
/// Whisper's own confidence metadata marks the segment as likely non-speech.
const LOW_CONFIDENCE_GHOSTS: &[&str] = &[
    "thank you",
    "thanks",
    "you",
    "bye",
    "goodbye",
    "okay",
    "ok",
    "yeah",
    "yes",
    "no",
    "شكرا",
    "شكراً",
    "نعم",
];

/// Standalone hesitation sounds stripped when `filter_fillers` is enabled.
/// Pure non-lexical hesitations only, so real words ("like", "so", "يعني")
/// are never lost unless the user adds them in `cleanup.extra_fillers`.
const DEFAULT_FILLERS: &[&str] = &[
    "um", "umm", "ummm", "uh", "uhh", "uhhh", "uhm", "er", "err", "erm", "hmm", "hmmm", "hm", "mm",
    "mmm", "ah", "ahh", "امم", "اممم", "إمم", "همم", "هممم", "آه", "أه", "ااه",
];

/// Cleans a single transcribed part according to `cfg`. Returns an empty string
/// when the part was dropped as a hallucination or consisted solely of fillers.
pub fn clean_transcript(t: &Transcript, cfg: &Cleanup) -> String {
    let text = t.text.trim();
    if text.is_empty() {
        return String::new();
    }
    if cfg.filter_hallucinations && is_hallucination(t) {
        return String::new();
    }
    if cfg.filter_fillers {
        strip_fillers(text, &cfg.extra_fillers)
    } else {
        collapse_spaces(text)
    }
}

/// Returns `true` when `t` looks like a Whisper silence/subtitle hallucination
/// rather than real speech.
pub fn is_hallucination(t: &Transcript) -> bool {
    let trimmed = t.text.trim();
    if trimmed.is_empty() {
        return true;
    }

    // Pure punctuation or non-speech bracketed annotations like "[Music]" / "(silence)" / "♪".
    if is_bracketed_non_speech(trimmed) || !trimmed.chars().any(char::is_alphanumeric) {
        return true;
    }

    let no_speech = t.no_speech_prob.unwrap_or(0.0);
    let logprob = t.avg_logprob.unwrap_or(0.0);
    let words: Vec<String> = trimmed
        .split_whitespace()
        .map(normalize_token)
        .filter(|w| !w.is_empty())
        .collect();

    if words.is_empty() {
        return true;
    }

    // Acoustic confidence gates from Whisper verbose_json.
    if no_speech >= 0.92 {
        return true;
    }
    if no_speech >= 0.80 && logprob <= -0.90 {
        return true;
    }
    if logprob <= -1.25 && words.len() <= 4 {
        return true;
    }

    // Known whole-part Whisper subtitle / outro artifacts.
    let joined = words.join(" ");
    if ARTIFACT_PHRASES
        .iter()
        .any(|p| joined == *p || joined.starts_with(&format!("{p} ")))
    {
        return true;
    }

    // Common short ghosts only when Whisper itself reports low confidence.
    let low_confidence = no_speech >= 0.45 || logprob <= -0.75;
    if low_confidence && LOW_CONFIDENCE_GHOSTS.iter().any(|g| joined == *g) {
        return true;
    }

    // Stuck decoder repetition loop (e.g. "the the the the the the").
    if is_repetition_loop(&words) {
        return true;
    }

    false
}

/// Strips standalone hesitation fillers (plus any user-configured `extra`)
/// while repairing surrounding punctuation and leading capitalization.
pub fn strip_fillers(text: &str, extra: &[String]) -> String {
    let mut fillers: Vec<String> = DEFAULT_FILLERS.iter().map(|s| (*s).to_owned()).collect();
    for item in extra {
        let norm = normalize_phrase(item);
        if !norm.is_empty() {
            fillers.push(norm);
        }
    }

    // Split into whitespace-separated tokens preserving punctuation on each token.
    let raw_tokens: Vec<&str> = text.split_whitespace().collect();
    if raw_tokens.is_empty() {
        return String::new();
    }

    let first_was_capitalized = raw_tokens[0]
        .chars()
        .find(|c| c.is_alphabetic())
        .is_some_and(char::is_uppercase);

    // Multi-word fillers (if configured in `extra_fillers`) + single-word fillers.
    let mut single_fillers = Vec::new();
    let mut multi_fillers: Vec<Vec<String>> = Vec::new();
    for f in fillers {
        let parts: Vec<String> = f.split_whitespace().map(str::to_owned).collect();
        if parts.len() == 1 {
            single_fillers.push(parts.into_iter().next().unwrap());
        } else if parts.len() > 1 {
            multi_fillers.push(parts);
        }
    }
    // Longest phrases first so greedy matching prefers full matches.
    multi_fillers.sort_by_key(|p| std::cmp::Reverse(p.len()));

    let norms: Vec<String> = raw_tokens.iter().map(|t| normalize_token(t)).collect();
    let mut out: Vec<String> = Vec::with_capacity(raw_tokens.len());
    let mut capitalize_next = false;
    let mut i = 0;

    while i < raw_tokens.len() {
        // Check multi-word filler match starting at i.
        if let Some(len) = multi_fillers.iter().find_map(|phrase| {
            let n = phrase.len();
            (i + n <= norms.len() && norms[i..i + n] == phrase[..]).then_some(n)
        }) {
            let last_tok = raw_tokens[i + len - 1];
            carry_terminal_punct(last_tok, &mut out, &mut capitalize_next, i == 0);
            i += len;
            continue;
        }

        // Check single-word filler match.
        let norm = &norms[i];
        if !norm.is_empty() && single_fillers.iter().any(|f| f == norm) {
            carry_terminal_punct(raw_tokens[i], &mut out, &mut capitalize_next, i == 0);
            i += 1;
            continue;
        }

        let mut tok = raw_tokens[i].to_owned();
        // Clean stray leading comma left after an earlier filler was dropped.
        if out.is_empty() {
            tok = tok
                .trim_start_matches([',', ';', ':', '-', '—', '،'])
                .to_owned();
        }
        if tok.is_empty() {
            i += 1;
            continue;
        }
        if capitalize_next || (out.is_empty() && first_was_capitalized) {
            tok = capitalize_first_letter(&tok);
            capitalize_next = false;
        }
        out.push(tok);
        i += 1;
    }

    // Repair orphaned trailing comma/semicolon (e.g. "Hello, uh." -> "Hello.").
    let joined = repair_punctuation(&out.join(" "));
    if !joined.chars().any(char::is_alphanumeric) {
        String::new()
    } else {
        joined
    }
}

/// Removes overlapping leading words from `next` that already appeared at the
/// end of `prev` (used when a forced `max_part` split retained overlapping
/// audio so Whisper could hear full word context across the cut).
pub fn strip_overlap(prev: &str, next: &str) -> String {
    let prev_tokens: Vec<&str> = prev.split_whitespace().collect();
    let next_tokens: Vec<&str> = next.split_whitespace().collect();
    if prev_tokens.is_empty() || next_tokens.is_empty() {
        return next.trim().to_owned();
    }

    let prev_norm: Vec<String> = prev_tokens.iter().map(|t| normalize_token(t)).collect();
    let next_norm: Vec<String> = next_tokens.iter().map(|t| normalize_token(t)).collect();
    let max_k = prev_norm.len().min(next_norm.len()).min(16);

    // 1. Exact suffix/prefix match (longest first).
    let mut drop_n = 0usize;
    for k in (1..=max_k).rev() {
        let p_slice = &prev_norm[prev_norm.len() - k..];
        let n_slice = &next_norm[..k];
        if p_slice == n_slice && n_slice.iter().all(|w| !w.is_empty()) {
            drop_n = k;
            break;
        }
    }

    // 2. Tolerance for 1 clipped/drifted word right at the cut edge:
    // match `prev[len - k - 1 .. len - 1]` against `next[0 .. k]` (requiring
    // at least 2 consecutive matching words) and drop `k + 1` tokens if the
    // following word in `next` shares a prefix with the clipped trailing word
    // of `prev`, or drop `k` tokens otherwise.
    if drop_n == 0 && prev_norm.len() >= 3 && next_norm.len() >= 2 {
        let max_shift = (prev_norm.len() - 1).min(next_norm.len()).min(16);
        for k in (2..=max_shift).rev() {
            let p_slice = &prev_norm[prev_norm.len() - 1 - k..prev_norm.len() - 1];
            let n_slice = &next_norm[..k];
            if p_slice == n_slice && n_slice.iter().all(|w| !w.is_empty()) {
                let tail = &prev_norm[prev_norm.len() - 1];
                let clipped_match = next_norm.get(k).is_some_and(|w| {
                    !tail.is_empty()
                        && (w.starts_with(tail.as_str()) || tail.starts_with(w.as_str()))
                });
                drop_n = if clipped_match { k + 1 } else { k };
                break;
            }
        }
    }

    if drop_n == 0 {
        return next.trim().to_owned();
    }
    if drop_n >= next_tokens.len() {
        return String::new();
    }
    repair_punctuation(&next_tokens[drop_n..].join(" "))
}

/// If a stripped filler ended with sentence-ending punctuation (`.`, `?`, `!`),
/// transfer it onto the previous word (replacing any trailing comma) and mark
/// the next word to be capitalized.
fn carry_terminal_punct(tok: &str, out: &mut [String], capitalize_next: &mut bool, at_start: bool) {
    let trimmed = tok.trim_end_matches(['"', '\'', ')', ']']);
    let terminal = trimmed
        .chars()
        .last()
        .filter(|c| matches!(c, '.' | '?' | '!' | '؟'));
    if let Some(end_ch) = terminal {
        if let Some(prev) = out.last_mut() {
            let stripped = prev.trim_end_matches([',', ';', ':', '،']);
            if !stripped.ends_with(['.', '?', '!', '؟']) {
                *prev = format!("{stripped}{end_ch}");
            }
            *capitalize_next = true;
        } else if at_start {
            *capitalize_next = true;
        }
    } else if at_start {
        *capitalize_next = true;
    }
}

fn repair_punctuation(s: &str) -> String {
    let collapsed = collapse_spaces(s);
    // Remove duplicate commas or comma right before terminal punctuation.
    let mut out = String::with_capacity(collapsed.len());
    let chars: Vec<char> = collapsed.chars().collect();
    for (idx, &ch) in chars.iter().enumerate() {
        let next = chars.get(idx + 1).copied();
        if matches!(ch, ',' | '،') && matches!(next, Some('.' | '?' | '!' | '؟' | ',' | '،')) {
            continue;
        }
        out.push(ch);
    }
    out.trim_matches(|c: char| c.is_whitespace())
        .trim_start_matches([',', ';', ':', '،'])
        .trim()
        .to_owned()
}

fn capitalize_first_letter(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut done = false;
    for ch in s.chars() {
        if !done && ch.is_alphabetic() {
            for up in ch.to_uppercase() {
                out.push(up);
            }
            done = true;
        } else {
            out.push(ch);
        }
    }
    out
}

fn is_bracketed_non_speech(s: &str) -> bool {
    let pairs = [('[', ']'), ('(', ')'), ('*', '*'), ('♪', '♪')];
    pairs
        .iter()
        .any(|&(open, close)| s.starts_with(open) && s.ends_with(close) && s.len() > 2)
}

fn is_repetition_loop(words: &[String]) -> bool {
    if words.len() < 6 {
        return false;
    }
    let mut counts = std::collections::HashMap::<&str, usize>::new();
    for w in words {
        *counts.entry(w.as_str()).or_insert(0) += 1;
    }
    let max = counts.values().copied().max().unwrap_or(0);
    // More than 75% identical words (e.g. "you you you you you you").
    max * 4 > words.len() * 3
}

fn normalize_token(tok: &str) -> String {
    tok.trim_matches(|c: char| !c.is_alphanumeric() && c != '\'')
        .to_lowercase()
}

fn normalize_phrase(phrase: &str) -> String {
    phrase
        .split_whitespace()
        .map(normalize_token)
        .filter(|w| !w.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

fn collapse_spaces(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(text: &str, no_speech_prob: Option<f32>, avg_logprob: Option<f32>) -> Transcript {
        Transcript {
            text: text.into(),
            language: Some("english".into()),
            avg_logprob,
            no_speech_prob,
        }
    }

    #[test]
    fn drops_known_whisper_hallucinations_but_keeps_real_speech() {
        let cfg = Cleanup::default();
        assert_eq!(
            clean_transcript(&t("Thank you for watching!", Some(0.1), Some(-0.2)), &cfg),
            ""
        );
        assert_eq!(
            clean_transcript(&t("Subtitles by Amara.org", Some(0.1), Some(-0.2)), &cfg),
            ""
        );
        assert_eq!(
            clean_transcript(&t("[Music]", Some(0.1), Some(-0.2)), &cfg),
            ""
        );
        assert_eq!(
            clean_transcript(&t("اشترك في القناة.", Some(0.1), Some(-0.2)), &cfg),
            ""
        );
        assert_eq!(clean_transcript(&t("...", Some(0.1), Some(-0.2)), &cfg), "");
        assert_eq!(
            clean_transcript(&t("the the the the the the", Some(0.2), Some(-0.4)), &cfg),
            ""
        );

        // Real "Thank you." with confident speech is kept; low-confidence ghost is dropped.
        assert_eq!(
            clean_transcript(&t("Thank you.", Some(0.05), Some(-0.15)), &cfg),
            "Thank you."
        );
        assert_eq!(
            clean_transcript(&t("Thank you.", Some(0.65), Some(-0.5)), &cfg),
            ""
        );
        // Real sentence mentioning the phrase stays intact.
        assert_eq!(
            clean_transcript(
                &t(
                    "Please tell them thank you for watching the demo.",
                    Some(0.05),
                    Some(-0.2)
                ),
                &cfg
            ),
            "Please tell them thank you for watching the demo."
        );
    }

    #[test]
    fn drops_high_no_speech_confidence_segments() {
        let cfg = Cleanup::default();
        assert_eq!(
            clean_transcript(&t("some phantom noise", Some(0.95), Some(-0.4)), &cfg),
            ""
        );
        assert_eq!(
            clean_transcript(&t("maybe noise", Some(0.82), Some(-1.0)), &cfg),
            ""
        );
        assert_eq!(
            clean_transcript(&t("Hello world", Some(0.12), Some(-0.2)), &cfg),
            "Hello world"
        );
    }

    #[test]
    fn strips_english_and_arabic_fillers_cleanly() {
        let cfg = Cleanup::default();
        assert_eq!(
            clean_transcript(&t("Um, hello, uh, world.", Some(0.05), Some(-0.2)), &cfg),
            "Hello, world."
        );
        assert_eq!(
            clean_transcript(
                &t("I want to, erm, test this, uh.", Some(0.05), Some(-0.2)),
                &cfg
            ),
            "I want to, test this."
        );
        assert_eq!(
            clean_transcript(&t("امم مرحبا، آه كيف حالك؟", Some(0.05), Some(-0.2)), &cfg),
            "مرحبا، كيف حالك؟"
        );
        // Never strips substrings of real words.
        assert_eq!(
            clean_transcript(
                &t("My umbrella in summer on earth.", Some(0.05), Some(-0.2)),
                &cfg
            ),
            "My umbrella in summer on earth."
        );
        // Pure filler part becomes empty.
        assert_eq!(
            clean_transcript(&t("Um, uh...", Some(0.05), Some(-0.2)), &cfg),
            ""
        );
    }

    #[test]
    fn supports_extra_multiword_fillers() {
        let cfg = Cleanup {
            filter_hallucinations: true,
            filter_fillers: true,
            extra_fillers: vec!["you know".into(), "يعني".into()],
        };
        assert_eq!(
            clean_transcript(
                &t("So, you know, let's ship it.", Some(0.05), Some(-0.2)),
                &cfg
            ),
            "So, let's ship it."
        );
        assert_eq!(
            clean_transcript(&t("هذا يعني رائع", Some(0.05), Some(-0.2)), &cfg),
            "هذا رائع"
        );
    }

    #[test]
    fn strips_overlapped_boundary_words_across_forced_splits() {
        assert_eq!(
            strip_overlap("we are going to build this", "build this feature today"),
            "feature today"
        );
        // Punctuation & case differences at the boundary still match cleanly.
        assert_eq!(
            strip_overlap("Hello world.", "World, how are you?"),
            "how are you?"
        );
        // Arabic overlap.
        assert_eq!(
            strip_overlap("مرحبا بكم في هذا", "في هذا المشروع الجديد"),
            "المشروع الجديد"
        );
        // Clipped trailing word right at the cut edge.
        assert_eq!(
            strip_overlap("I was going to the stor", "going to the store today"),
            "today"
        );
        // Entire second part already covered -> empty.
        assert_eq!(strip_overlap("one two three", "two three"), "");
        // Unrelated text stays untouched.
        assert_eq!(
            strip_overlap("first sentence.", "second sentence."),
            "second sentence."
        );
    }
}
