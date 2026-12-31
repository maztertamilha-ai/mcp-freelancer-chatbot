document.addEventListener("DOMContentLoaded", () => {
    const chatMessages = document.getElementById("chatMessages");
    const welcomeScreen = document.getElementById("welcomeScreen");
    const userInput = document.getElementById("userInput");
    const sendBtn = document.getElementById("sendBtn");
    const mcpBadge = document.getElementById("mcpBadge");
    const settingsBtn = document.getElementById("settingsBtn");
    const settingsModal = document.getElementById("settingsModal");
    const closeModalBtn = document.getElementById("closeModalBtn");
    const authStatusText = document.getElementById("authStatusText");
    const authActionContainer = document.getElementById("authActionContainer");
    const newChatBtn = document.getElementById("newChatBtn");

    let history = [];

    // Check status on load
    checkMcpStatus();

    // Auto-resize textarea
    userInput.addEventListener("input", function() {
        this.style.height = "auto";
        this.style.height = (this.scrollHeight) + "px";
        sendBtn.disabled = !this.value.trim();
    });

    userInput.addEventListener("keydown", (e) => {
        if (e.key === "Enter" && !e.shiftKey) {
            e.preventDefault();
            if (userInput.value.trim()) {
                sendMessage();
            }
        }
    });

    sendBtn.addEventListener("click", () => {
        if (userInput.value.trim()) {
            sendMessage();
        }
    });

    // Suggestion cards
    document.querySelectorAll(".suggestion-card").forEach(card => {
        card.addEventListener("click", () => {
            userInput.value = card.getAttribute("data-prompt");
            userInput.style.height = "auto";
            userInput.style.height = (userInput.scrollHeight) + "px";
            sendBtn.disabled = false;
            sendMessage();
        });
    });

    // Settings Modal
    settingsBtn.addEventListener("click", () => {
        settingsModal.style.display = "flex";
        loadModalStatus();
    });

    closeModalBtn.addEventListener("click", () => {
        settingsModal.style.display = "none";
    });

    window.addEventListener("click", (e) => {
        if (e.target === settingsModal) {
            settingsModal.style.display = "none";
        }
    });

    newChatBtn.addEventListener("click", () => {
        history = [];
        chatMessages.innerHTML = "";
        chatMessages.appendChild(welcomeScreen);
        welcomeScreen.style.display = "flex";
    });

    async function checkMcpStatus() {
        try {
            const res = await fetch("/api/mcp/status");
            const data = await res.json();
            const userProfile = document.getElementById("userProfile");
            const usernameEmail = document.getElementById("usernameEmail");
            if (data.authenticated) {
                mcpBadge.innerHTML = `<i class="fa-solid fa-circle"></i> Connected (${data.tools_count !== null ? data.tools_count + ' tools' : 'active'})`;
                mcpBadge.classList.add("connected");
                if (userProfile && usernameEmail) {
                    userProfile.style.display = "flex";
                    usernameEmail.textContent = data.email || "maztertamilha@gmail.com";
                }
            } else {
                mcpBadge.innerHTML = `<i class="fa-solid fa-circle"></i> Not Connected (Click Settings)`;
                mcpBadge.classList.remove("connected");
                if (userProfile) {
                    userProfile.style.display = "none";
                }
            }
        } catch (err) {
            mcpBadge.innerHTML = `<i class="fa-solid fa-circle"></i> Offline`;
        }
    }

    async function loadModalStatus() {
        authStatusText.textContent = "Checking connection...";
        try {
            const res = await fetch("/api/mcp/status");
            const data = await res.json();
            if (data.authenticated) {
                authStatusText.textContent = `Connected successfully. Expires: ${data.token_expires_at ? new Date(data.token_expires_at * 1000).toLocaleString() : 'active'}. Scopes: ${data.scopes.join(', ')}`;
                authActionContainer.innerHTML = `<button class="btn-danger" id="disconnectBtn">Disconnect Account</button>`;
                document.getElementById("disconnectBtn").addEventListener("click", disconnectAccount);
            } else {
                authStatusText.textContent = "Not connected to Freelancer. Connect your account to enable MCP tools.";
                authActionContainer.innerHTML = `<button class="btn-primary" id="connectBtn">Connect Freelancer Account</button>`;
                document.getElementById("connectBtn").addEventListener("click", startOAuth);
            }
        } catch (err) {
            authStatusText.textContent = "Error checking status: " + err.message;
        }
    }

    async function startOAuth() {
        try {
            const res = await fetch("/api/oauth/start");
            const data = await res.json();
            if (data.authorize_url) {
                window.location.href = data.authorize_url;
            } else {
                alert(data.message || "Failed to start OAuth");
            }
        } catch (err) {
            alert("Error starting OAuth: " + err.message);
        }
    }

    async function disconnectAccount() {
        if (!confirm("Disconnect your Freelancer account?")) return;
        try {
            await fetch("/api/oauth/disconnect", { method: "POST" });
            loadModalStatus();
            checkMcpStatus();
        } catch (err) {
            alert("Error disconnecting: " + err.message);
        }
    }

    async function sendMessage() {
        const text = userInput.value.trim();
        if (!text) return;

        if (welcomeScreen.parentNode === chatMessages) {
            chatMessages.removeChild(welcomeScreen);
        }

        // Add user message
        appendMessage("user", text);
        userInput.value = "";
        userInput.style.height = "auto";
        sendBtn.disabled = true;

        // Add loading indicator
        const loadingId = appendLoading();

        try {
            const res = await fetch("/api/chat", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ message: text, history: history })
            });

            removeLoading(loadingId);

            if (res.status === 401) {
                appendMessage("assistant", "⚠️ **Authentication required**: Please connect your Freelancer account in **Settings** first.");
                return;
            }

            const data = await res.json();
            if (data.error) {
                appendMessage("assistant", `❌ Error: ${data.message || data.error}`);
                return;
            }

            // Display tool calls if any
            if (data.tool_calls && data.tool_calls.length > 0) {
                data.tool_calls.forEach(tc => {
                    appendToolCall(tc);
                });
            }

            // Display reply
            const reply = data.reply || data.message || JSON.stringify(data);
            appendMessage("assistant", reply);

            // Update history
            history.push({ role: "user", content: text });
            history.push({ role: "assistant", content: reply });

        } catch (err) {
            removeLoading(loadingId);
            appendMessage("assistant", "❌ Network error: " + err.message);
        }
    }

    function appendMessage(role, text) {
        const div = document.createElement("div");
        div.className = `message ${role}`;
        div.innerHTML = `
            <div class="message-content">
                ${formatMessageText(text)}
            </div>
        `;
        chatMessages.appendChild(div);
        chatMessages.scrollTop = chatMessages.scrollHeight;
    }

    function appendToolCall(tc) {
        const div = document.createElement("div");
        div.className = "tool-call-box";
        div.innerHTML = `
            <div class="tool-call-header">
                <span><i class="fa-solid fa-wrench"></i> MCP Tool: <strong>${escapeHtml(tc.name)}</strong></span>
                <i class="fa-solid fa-chevron-down"></i>
            </div>
            <div class="tool-call-body" style="display: none;">
                <strong>Arguments:</strong> ${escapeHtml(JSON.stringify(tc.arguments, null, 2))}
                <br><br>
                <strong>Result:</strong> ${escapeHtml(JSON.stringify(tc.result, null, 2))}
            </div>
        `;
        
        div.querySelector(".tool-call-header").addEventListener("click", () => {
            const body = div.querySelector(".tool-call-body");
            body.style.display = body.style.display === "none" ? "block" : "none";
        });

        chatMessages.appendChild(div);
        chatMessages.scrollTop = chatMessages.scrollHeight;
    }

    function appendLoading() {
        const id = "loading-" + Date.now();
        const div = document.createElement("div");
        div.id = id;
        div.className = "message assistant";
        div.innerHTML = `<div class="message-content"><i class="fa-solid fa-spinner fa-spin"></i> Thinking & querying MCP...</div>`;
        chatMessages.appendChild(div);
        chatMessages.scrollTop = chatMessages.scrollHeight;
        return id;
    }

    function removeLoading(id) {
        const el = document.getElementById(id);
        if (el) el.remove();
    }

    function formatMessageText(text) {
        // Basic markdown-like formatting for bold and newlines
        return escapeHtml(text)
            .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')
            .replace(/\n/g, '<br>');
    }

    function escapeHtml(str) {
        return String(str)
            .replace(/&/g, '&amp;')
            .replace(/</g, '&lt;')
            .replace(/>/g, '&gt;')
            .replace(/"/g, '&quot;');
    }
});
