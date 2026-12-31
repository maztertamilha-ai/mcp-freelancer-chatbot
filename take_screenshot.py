import asyncio
import uvicorn
from playwright.async_api import async_playwright
from backend.main import app

async def run_screenshot():
    # Start uvicorn server in background task
    config = uvicorn.Config(app=app, host="127.0.0.1", port=8000, log_level="warning")
    server = uvicorn.Server(config)
    server_task = asyncio.create_task(server.serve())

    # Wait for server to start
    await asyncio.sleep(1)

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        page = await browser.new_page(viewport={"width": 1280, "height": 800})
        
        # Open chat page
        await page.goto("http://127.0.0.1:8000")
        await page.wait_for_load_state("networkidle")
        
        # Take screenshot of main chat interface
        os_dirs = "mcp-chatbot-demo/screenshots"
        import os
        os.makedirs(os_dirs, exist_ok=True)
        
        await page.screenshot(path="mcp-chatbot-demo/screenshots/chat-interface.png", full_page=True)
        print("Captured chat-interface.png")

        # Open settings modal
        await page.click("#settingsBtn")
        await page.wait_for_selector("#settingsModal", state="visible")
        await asyncio.sleep(0.5)
        await page.screenshot(path="mcp-chatbot-demo/screenshots/settings-modal.png", full_page=True)
        print("Captured settings-modal.png")

        await browser.close()

    # Stop server
    server.should_exit = True
    await server_task

if __name__ == "__main__":
    asyncio.run(run_screenshot())
