import asyncio
import os
import uvicorn
from playwright.async_api import async_playwright
from backend.main import app

async def record_demo():
    video_dir = "mcp-chatbot-demo/screenshots/video"
    os.makedirs(video_dir, exist_ok=True)

    # Start uvicorn server in background task
    config = uvicorn.Config(app=app, host="127.0.0.1", port=8000, log_level="warning")
    server = uvicorn.Server(config)
    server_task = asyncio.create_task(server.serve())

    await asyncio.sleep(1)

    async with async_playwright() as p:
        # Launch browser with video recording enabled
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context(
            viewport={"width": 1280, "height": 800},
            record_video_dir=video_dir,
            record_video_size={"width": 1280, "height": 800}
        )
        page = await context.new_page()

        # 1. Load homepage
        await page.goto("http://127.0.0.1:8000")
        await page.wait_for_load_state("networkidle")
        await asyncio.sleep(2)

        # 2. Click settings button to open OAuth modal
        await page.click("#settingsBtn")
        await page.wait_for_selector("#settingsModal", state="visible")
        await asyncio.sleep(2)

        # 3. Close modal
        await page.click(".close-modal")
        await asyncio.sleep(1)

        # 4. Type a query in the chat input
        await page.fill("#userInput", "Find React Native fintech app projects on Freelancer")
        await asyncio.sleep(1)

        # 5. Click send button
        await page.click("#sendBtn")
        await asyncio.sleep(3)

        # Close context to finish recording and flush video file
        await context.close()
        await browser.close()

    server.should_exit = True
    await server_task
    print("Video recording completed successfully.")

if __name__ == "__main__":
    asyncio.run(record_demo())
