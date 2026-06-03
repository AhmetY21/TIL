# Palette's Journal

## 2026-02-13 - Retrofitting Navigation Headers
**Learning:** When injecting navigation components into existing HTML files, CSS conflicts (like absolute positioning on buttons) must be explicitly overridden (e.g., `position: static`) rather than just appending new styles, as the old styles might still apply.
**Action:** When migrating UI components, check for and neutralize conflicting legacy CSS properties in the migration script.

## 2026-02-13 - [Adding Copy Button to Code Blocks]
**Learning:** When injecting JavaScript into Python f-string templates, remember to escape curly braces (`{` -> `{{`, `}` -> `}}`) to avoid syntax errors and runtime crashes. This is especially tricky when mixing CSS and JS in the same f-string block.
**Action:** Always verify f-string template injections with a unit test that parses the output or checks for successful execution.

## 2026-02-13 - [Universal Focus Rings]
**Learning:** To maintain accessibility standards and ensure uniform coverage across all interactive elements, `:focus-visible` should be applied globally using the universal selector (`*:focus-visible`) rather than targeting individual elements, supporting and visually indicating keyboard navigation while preventing unwanted focus rings during mouse interactions.
**Action:** When working on a project without global focus rings, implement a universal `*:focus-visible` rule early to establish a baseline for keyboard accessibility.
