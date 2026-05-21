# Palette's Journal

## 2026-02-13 - Retrofitting Navigation Headers
**Learning:** When injecting navigation components into existing HTML files, CSS conflicts (like absolute positioning on buttons) must be explicitly overridden (e.g., `position: static`) rather than just appending new styles, as the old styles might still apply.
**Action:** When migrating UI components, check for and neutralize conflicting legacy CSS properties in the migration script.

## 2026-02-13 - [Adding Copy Button to Code Blocks]
**Learning:** When injecting JavaScript into Python f-string templates, remember to escape curly braces (`{` -> `{{`, `}` -> `}}`) to avoid syntax errors and runtime crashes. This is especially tricky when mixing CSS and JS in the same f-string block.
**Action:** Always verify f-string template injections with a unit test that parses the output or checks for successful execution.

## 2026-02-13 - [Global Keyboard Accessibility]
**Learning:** To satisfy keyboard accessibility requirements while maintaining consistent UX across static and dynamically generated files without external design dependencies, a global `*:focus-visible` selector combined with a `.skip-link` and a programmatic `#main-content:focus { outline: none; }` wrapper forms a highly effective native solution.
**Action:** Always verify that interactive elements receive a distinct focus state during keyboard navigation (`Tab`) and provide a bypass for redundant headers using the `skip-link` to `main` pattern. Ensure `tabindex="-1"` is set on the target to make it programmatically focusable without interrupting the regular document flow.
