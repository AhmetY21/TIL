# Palette's Journal

## 2026-02-13 - Retrofitting Navigation Headers
**Learning:** When injecting navigation components into existing HTML files, CSS conflicts (like absolute positioning on buttons) must be explicitly overridden (e.g., `position: static`) rather than just appending new styles, as the old styles might still apply.
**Action:** When migrating UI components, check for and neutralize conflicting legacy CSS properties in the migration script.

## 2026-02-13 - [Adding Copy Button to Code Blocks]
**Learning:** When injecting JavaScript into Python f-string templates, remember to escape curly braces (`{` -> `{{`, `}` -> `}}`) to avoid syntax errors and runtime crashes. This is especially tricky when mixing CSS and JS in the same f-string block.
**Action:** Always verify f-string template injections with a unit test that parses the output or checks for successful execution.

## 2026-02-28 - Focus Visible Styling for Mouse vs Keyboard
**Learning:** Using `*:focus` for interactive elements like copy buttons forces an outline even on mouse clicks, which can cause lingering, unwanted outlines after interaction.
**Action:** Use `*:focus-visible` instead to ensure accessibility outlines only appear during keyboard navigation, while keeping click interactions visually clean. Apply globally using the universal selector (`*`) to ensure all interactive elements receive appropriate focus rings.
