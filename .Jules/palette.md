# Palette's Journal

## 2026-02-13 - Retrofitting Navigation Headers
**Learning:** When injecting navigation components into existing HTML files, CSS conflicts (like absolute positioning on buttons) must be explicitly overridden (e.g., `position: static`) rather than just appending new styles, as the old styles might still apply.
**Action:** When migrating UI components, check for and neutralize conflicting legacy CSS properties in the migration script.

## 2026-02-13 - [Adding Copy Button to Code Blocks]
**Learning:** When injecting JavaScript into Python f-string templates, remember to escape curly braces (`{` -> `{{`, `}` -> `}}`) to avoid syntax errors and runtime crashes. This is especially tricky when mixing CSS and JS in the same f-string block.
**Action:** Always verify f-string template injections with a unit test that parses the output or checks for successful execution.

## 2026-02-13 - Universal Keyboard Focus States
**Learning:** Adding the `:focus-visible` pseudo-class (rather than just `:focus`) universally via `*:focus-visible` ensures that keyboard navigation outlines are clearly visible to users relying on Tab key navigation, while preventing unwanted focus rings during typical mouse or touch interactions. This creates a balanced, accessible experience.
**Action:** Default to using `*:focus-visible` with a high-contrast outline color (and offset) when retrofitting global accessibility standards across static and generated HTML environments.
