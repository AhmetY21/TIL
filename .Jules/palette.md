# Palette's Journal

## 2026-02-13 - Retrofitting Navigation Headers
**Learning:** When injecting navigation components into existing HTML files, CSS conflicts (like absolute positioning on buttons) must be explicitly overridden (e.g., `position: static`) rather than just appending new styles, as the old styles might still apply.
**Action:** When migrating UI components, check for and neutralize conflicting legacy CSS properties in the migration script.

## 2026-02-13 - [Adding Copy Button to Code Blocks]
**Learning:** When injecting JavaScript into Python f-string templates, remember to escape curly braces (`{` -> `{{`, `}` -> `}}`) to avoid syntax errors and runtime crashes. This is especially tricky when mixing CSS and JS in the same f-string block.
**Action:** Always verify f-string template injections with a unit test that parses the output or checks for successful execution.

## 2026-02-13 - Focus Visible Outline Implementation
**Learning:** Adding a universal `:focus-visible` outline in CSS (`*:focus-visible`) is an effective and safe way to retroactively enhance keyboard accessibility across all interactive elements (links, buttons, etc.) in static and generated HTML without forcing unwanted focus rings for mouse interactions. It is critical to duplicate these rules inside HTML templates in Python generator scripts, ensuring to escape CSS braces (`{` -> `{{`) in f-strings.
**Action:** When working on web apps that lack consistent focus states, consider dropping a global `:focus-visible` rule in the base styles to ensure immediate keyboard a11y coverage.
