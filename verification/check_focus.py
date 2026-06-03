from playwright.sync_api import sync_playwright
import os

def check_focus():
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.goto(f"file://{os.path.abspath('index.html')}")

        # Press Tab to focus the first element (the theme toggle button)
        page.keyboard.press("Tab")

        # Take a screenshot showing the focus ring
        page.screenshot(path="verification/focus_test.png")

        browser.close()

if __name__ == "__main__":
    check_focus()
