# Palette's Journal

## 2026-02-13 - Retrofitting Navigation Headers
**Learning:** When injecting navigation components into existing HTML files, CSS conflicts (like absolute positioning on buttons) must be explicitly overridden (e.g., `position: static`) rather than just appending new styles, as the old styles might still apply.
**Action:** When migrating UI components, check for and neutralize conflicting legacy CSS properties in the migration script.

## 2026-02-13 - [Adding Copy Button to Code Blocks]
**Learning:** When injecting JavaScript into Python f-string templates, remember to escape curly braces (`{` -> `{{`, `}` -> `}}`) to avoid syntax errors and runtime crashes. This is especially tricky when mixing CSS and JS in the same f-string block.
**Action:** Always verify f-string template injections with a unit test that parses the output or checks for successful execution.

## 2024-05-10 - Keyboard Navigation Enhancement
**Learning:** Adding explicit `:focus-visible` styling universally ensures keyboard navigation is clearly visible for accessibility, without introducing unwanted focus rings for mouse/touch interactions.
**Action:** Applied a global `*:focus-visible` rule in the static index page and dynamic Python HTML generation templates to ensure all interactive elements display a standardized focus ring, varying appropriately for light and dark modes.
