# Palette's Journal

## 2026-02-13 - Retrofitting Navigation Headers
**Learning:** When injecting navigation components into existing HTML files, CSS conflicts (like absolute positioning on buttons) must be explicitly overridden (e.g., `position: static`) rather than just appending new styles, as the old styles might still apply.
**Action:** When migrating UI components, check for and neutralize conflicting legacy CSS properties in the migration script.

## 2026-02-13 - [Adding Copy Button to Code Blocks]
**Learning:** When injecting JavaScript into Python f-string templates, remember to escape curly braces (`{` -> `{{`, `}` -> `}}`) to avoid syntax errors and runtime crashes. This is especially tricky when mixing CSS and JS in the same f-string block.
**Action:** Always verify f-string template injections with a unit test that parses the output or checks for successful execution.
## 2026-06-14 - Focus Visible Styles
**Learning:** Implementing `:focus-visible` globally provides crucial keyboard navigation feedback without degrading the mouse interaction experience. It is important to mirror these styles identically across static templates (like index.html) and dynamically generated HTML to ensure a uniform experience.
**Action:** Always check and implement `:focus-visible` for custom interactive elements, and consider establishing it as a global baseline for any new front-end layout.
