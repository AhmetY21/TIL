# Palette's Journal

## 2026-02-13 - Retrofitting Navigation Headers
**Learning:** When injecting navigation components into existing HTML files, CSS conflicts (like absolute positioning on buttons) must be explicitly overridden (e.g., `position: static`) rather than just appending new styles, as the old styles might still apply.
**Action:** When migrating UI components, check for and neutralize conflicting legacy CSS properties in the migration script.

## 2026-02-13 - [Adding Copy Button to Code Blocks]
**Learning:** When injecting JavaScript into Python f-string templates, remember to escape curly braces (`{` -> `{{`, `}` -> `}}`) to avoid syntax errors and runtime crashes. This is especially tricky when mixing CSS and JS in the same f-string block.
**Action:** Always verify f-string template injections with a unit test that parses the output or checks for successful execution.

## 2026-05-07 - Enhance Keyboard Navigation Focus States
**Learning:** Relying on default browser focus rings is insufficient for custom UI components and accessibility. The  pseudo-class allows providing highly visible focus rings for keyboard users while gracefully hiding them for mouse/touch interactions.
**Action:** Always implement explicit, high-contrast  styles on interactive elements and provide equivalent variants for dark mode.

## 2026-02-13 - Enhance Keyboard Navigation Focus States
**Learning:** Relying on default browser focus rings is insufficient for custom UI components and accessibility. The `:focus-visible` pseudo-class allows providing highly visible focus rings for keyboard users while gracefully hiding them for mouse/touch interactions.
**Action:** Always implement explicit, high-contrast `:focus-visible` styles on interactive elements and provide equivalent variants for dark mode.
