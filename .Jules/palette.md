# Palette's Journal

## 2026-02-13 - Retrofitting Navigation Headers
**Learning:** When injecting navigation components into existing HTML files, CSS conflicts (like absolute positioning on buttons) must be explicitly overridden (e.g., `position: static`) rather than just appending new styles, as the old styles might still apply.
**Action:** When migrating UI components, check for and neutralize conflicting legacy CSS properties in the migration script.

## 2026-02-13 - [Adding Copy Button to Code Blocks]
**Learning:** When injecting JavaScript into Python f-string templates, remember to escape curly braces (`{` -> `{{`, `}` -> `}}`) to avoid syntax errors and runtime crashes. This is especially tricky when mixing CSS and JS in the same f-string block.
**Action:** Always verify f-string template injections with a unit test that parses the output or checks for successful execution.
## 2023-10-27 - Global Focus Outlines
**Learning:** Adding `*:focus-visible` to static HTML templates via Python strings requires careful handling of f-string escaping (`{{` vs `{}`) and understanding which CSS variables are available in each specific template context. Hardcoded hex values or specific `.dark` variant selectors must be used when CSS variables like `--primary` are not defined in the scope of a specific generated HTML page.
**Action:** Always verify the availability of CSS variables in the specific rendering context before using them in injected templates. Map missing variables back to their exact hex equivalents when necessary, especially across light/dark theme modes.
