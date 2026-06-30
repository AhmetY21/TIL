# Palette's Journal

## 2026-02-13 - Retrofitting Navigation Headers
**Learning:** When injecting navigation components into existing HTML files, CSS conflicts (like absolute positioning on buttons) must be explicitly overridden (e.g., `position: static`) rather than just appending new styles, as the old styles might still apply.
**Action:** When migrating UI components, check for and neutralize conflicting legacy CSS properties in the migration script.

## 2026-02-13 - [Adding Copy Button to Code Blocks]
**Learning:** When injecting JavaScript into Python f-string templates, remember to escape curly braces (`{` -> `{{`, `}` -> `}}`) to avoid syntax errors and runtime crashes. This is especially tricky when mixing CSS and JS in the same f-string block.
**Action:** Always verify f-string template injections with a unit test that parses the output or checks for successful execution.

## 2026-02-13 - Implementing Global Focus Visible Styles in Templates
**Learning:** When applying global `:focus-visible` styles to static HTML files built via Python templates, the required styles must be duplicated across all template variants (like `index.html` and the Python string formats). Furthermore, since the CSS is injected via f-strings in Python, you must use hardcoded colors rather than CSS variables (`var(--primary)`) if the variables are not defined in that specific template's context, and correctly handle dark mode targeting via `.dark *:focus-visible`.
**Action:** Before applying global styles in a templated environment, map out all contexts where the styles apply and verify the presence of required variables. Use hardcoded hex values in isolated templates, and ensure any dark mode variants specifically target the newly styled elements.
