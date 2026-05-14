# Palette's Journal

## 2026-02-13 - Retrofitting Navigation Headers
**Learning:** When injecting navigation components into existing HTML files, CSS conflicts (like absolute positioning on buttons) must be explicitly overridden (e.g., `position: static`) rather than just appending new styles, as the old styles might still apply.
**Action:** When migrating UI components, check for and neutralize conflicting legacy CSS properties in the migration script.

## 2026-02-13 - [Adding Copy Button to Code Blocks]
**Learning:** When injecting JavaScript into Python f-string templates, remember to escape curly braces (`{` -> `{{`, `}` -> `}}`) to avoid syntax errors and runtime crashes. This is especially tricky when mixing CSS and JS in the same f-string block.
**Action:** Always verify f-string template injections with a unit test that parses the output or checks for successful execution.

## 2026-05-14 - [Adding Skip Links & Focus Outlines]
**Learning:** When adding skip-to-content links and  styles to generated HTML files, ensure that the  wrapper has  and  to prevent screen reader/keyboard focus from causing an ugly visual artifact around the whole page body.
**Action:** Always test skip link navigation with a tool like Playwright, and visually verify that the  sequence lands smoothly without breaking page styling.

## 2025-02-14 - [Adding Skip Links & Focus Outlines]
**Learning:** When adding skip-to-content links and `:focus-visible` styles to generated HTML files, ensure that the `#main-content` wrapper has `tabindex="-1"` and `#main-content:focus { outline: none; }` to prevent screen reader/keyboard focus from causing an ugly visual artifact around the whole page body.
**Action:** Always test skip link navigation with a tool like Playwright, and visually verify that the `Tab` sequence lands smoothly without breaking page styling.
