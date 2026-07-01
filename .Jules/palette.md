# Palette's Journal

## 2026-02-13 - Retrofitting Navigation Headers
**Learning:** When injecting navigation components into existing HTML files, CSS conflicts (like absolute positioning on buttons) must be explicitly overridden (e.g., `position: static`) rather than just appending new styles, as the old styles might still apply.
**Action:** When migrating UI components, check for and neutralize conflicting legacy CSS properties in the migration script.

## 2026-02-13 - [Adding Copy Button to Code Blocks]
**Learning:** When injecting JavaScript into Python f-string templates, remember to escape curly braces (`{` -> `{{`, `}` -> `}}`) to avoid syntax errors and runtime crashes. This is especially tricky when mixing CSS and JS in the same f-string block.
**Action:** Always verify f-string template injections with a unit test that parses the output or checks for successful execution.

## 2026-02-13 - Focus Visible Outline Implementation
**Learning:** Adding a global `*:focus-visible` outline requires mirroring the specific color strategies of the target context. In static templates like `index.html` and `update_index_page`, using CSS variables (`var(--primary)`) works well. However, in `convert_md_to_html` where those variables aren't defined in the root context, hardcoded hex values (`#2563eb` and `#60a5fa` for dark mode) are necessary to ensure the focus ring renders correctly. Furthermore, upgrading `:focus` to `:focus-visible` on custom interactive elements (like the copy button) prevents the element from becoming stubbornly visible after a mouse click, keeping the visual experience clean for mouse users while supporting keyboard users.
**Action:** Always verify if a template environment natively supports existing design system CSS variables before applying them globally, and fallback to hardcoded equivalents if they do not. And prefer `:focus-visible` over `:focus` for UI components that toggle visibility or state to avoid lingering focus artifacts after mouse interaction.
