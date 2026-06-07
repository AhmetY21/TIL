# Palette's Journal

## 2026-02-13 - Retrofitting Navigation Headers
**Learning:** When injecting navigation components into existing HTML files, CSS conflicts (like absolute positioning on buttons) must be explicitly overridden (e.g., `position: static`) rather than just appending new styles, as the old styles might still apply.
**Action:** When migrating UI components, check for and neutralize conflicting legacy CSS properties in the migration script.

## 2026-02-13 - [Adding Copy Button to Code Blocks]
**Learning:** When injecting JavaScript into Python f-string templates, remember to escape curly braces (`{` -> `{{`, `}` -> `}}`) to avoid syntax errors and runtime crashes. This is especially tricky when mixing CSS and JS in the same f-string block.
**Action:** Always verify f-string template injections with a unit test that parses the output or checks for successful execution.

## 2026-02-13 - Focus Outline Context Management
**Learning:** When injecting globally-applied accessibility styles like `*:focus-visible` into multi-template generators (like `generate_lesson.py`), be aware of varying CSS variable environments. A template generating an `index.html` might have `--primary` defined, while a lesson template might not, requiring hardcoded fallback colors (and their respective `.dark` mode variants) to ensure the accessibility feature renders correctly across all generated content.
**Action:** Always verify the active CSS variable scope of the specific template you are injecting styles into, and explicitly test the styling in both light and dark modes to prevent missing focus states.
