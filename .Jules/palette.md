# Palette's Journal

## 2026-02-13 - Retrofitting Navigation Headers
**Learning:** When injecting navigation components into existing HTML files, CSS conflicts (like absolute positioning on buttons) must be explicitly overridden (e.g., `position: static`) rather than just appending new styles, as the old styles might still apply.
**Action:** When migrating UI components, check for and neutralize conflicting legacy CSS properties in the migration script.

## 2026-02-13 - [Adding Copy Button to Code Blocks]
**Learning:** When injecting JavaScript into Python f-string templates, remember to escape curly braces (`{` -> `{{`, `}` -> `}}`) to avoid syntax errors and runtime crashes. This is especially tricky when mixing CSS and JS in the same f-string block.
**Action:** Always verify f-string template injections with a unit test that parses the output or checks for successful execution.
## 2026-02-23 - Add Global Focus Visible Styles
**Learning:** Adding `*:focus-visible` ensures uniform keyboard accessibility and focus indicators across the entire app without needing to update individual components.
**Action:** Always implement a global `*:focus-visible` style rule, ensuring to support both light and dark themes using appropriate CSS variables or hardcoded colors depending on the context. Ensure that curly braces in inline CSS within python f-string templates are escaped using `{{ }}`.
