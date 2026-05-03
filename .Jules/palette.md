# Palette's Journal

## 2026-02-13 - Retrofitting Navigation Headers
**Learning:** When injecting navigation components into existing HTML files, CSS conflicts (like absolute positioning on buttons) must be explicitly overridden (e.g., `position: static`) rather than just appending new styles, as the old styles might still apply.
**Action:** When migrating UI components, check for and neutralize conflicting legacy CSS properties in the migration script.

## 2026-02-13 - [Adding Copy Button to Code Blocks]
**Learning:** When injecting JavaScript into Python f-string templates, remember to escape curly braces (`{` -> `{{`, `}` -> `}}`) to avoid syntax errors and runtime crashes. This is especially tricky when mixing CSS and JS in the same f-string block.
**Action:** Always verify f-string template injections with a unit test that parses the output or checks for successful execution.
## 2026-02-13 - Focus Styles in Dynamic Templates
**Learning:** Applying global accessibility styles like `*:focus-visible` to a project with both statically served files and dynamically generated f-string HTML templates requires adapting the syntax. In standard HTML/CSS, curly braces are single (`{}`) and variables like `var(--primary)` are standard, but inside Python f-strings, braces must be doubled (`{{`, `}}`) and, if the template lacks CSS variables, hex colors must be hardcoded (including `.dark` mode variants).
**Action:** Always verify the specific context (f-string vs static HTML, CSS variables vs hex values) when retrofitting global styles to ensure they render and function correctly.
