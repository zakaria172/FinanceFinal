console.log("FinPredict Script v2.1 loaded");

async function fetchWithAuth(url, options = {}) {
    const token = localStorage.getItem('token');
    const headers = {
        ...(options.headers || {}),
        'Authorization': `Bearer ${token}`
    };
    if (options.body && !(options.body instanceof FormData)) {
        headers['Content-Type'] = 'application/json';
    }
    return fetch(url, { ...options, headers });
}

document.addEventListener('DOMContentLoaded', () => {
    const tickerList = document.getElementById('ticker-list');
    const instrumentTitle = document.getElementById('selected-instrument');
    const tickerBadge = document.getElementById('selected-ticker');
    const lastDate = document.getElementById('last-date');

    // Stats elements
    const closePriceEl = document.getElementById('close-price');
    const volumeEl = document.getElementById('volume-val');
    const return1dEl = document.getElementById('return-1d');
    const vol5El = document.getElementById('volatility-5');

    // Indicator elements
    const sma5El = document.getElementById('sma-5');
    const sma10El = document.getElementById('sma-10');
    const sma20El = document.getElementById('sma-20');
    const vol10El = document.getElementById('vol-10');
    const vol20El = document.getElementById('vol-20');
    const logRetEl = document.getElementById('log-ret');

    // Simulator Elements
    const simRoiEl = document.getElementById('sim-roi');
    const simFinalEl = document.getElementById('sim-final');
    const simProfitEl = document.getElementById('sim-profit');

    let priceChart = null;
    let lastSimulationData = null; // Store context for FinBot

    // Dropdown elements
    const dropdown = document.getElementById('ticker-dropdown');
    const dropdownBtn = document.getElementById('dropdown-btn');
    const selectedTickerDisplay = document.getElementById('selected-ticker-display');

    // Toggle Dropdown
    dropdownBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        dropdown.classList.toggle('active');
        // Focus search input when opening
        if (dropdown.classList.contains('active')) {
            setTimeout(() => document.getElementById('ticker-search').focus(), 100);
        }
    });

    // Close on outside click
    document.addEventListener('click', (e) => {
        if (!dropdown.contains(e.target)) {
            dropdown.classList.remove('active');
        }
    });

    // Initialize ticker list
    Object.keys(dashboardData).forEach((instrument, index) => {
        const li = document.createElement('li');
        li.textContent = instrument;
        li.dataset.instrument = instrument;
        if (index === 0) {
            li.classList.add('active');
            selectedTickerDisplay.textContent = instrument;
        }

        li.addEventListener('click', () => {
            // Update active state in list
            document.querySelectorAll('#ticker-list li').forEach(el => el.classList.remove('active'));
            li.classList.add('active');

            // Update dashboard and dropdown display
            updateDashboard(instrument);
            selectedTickerDisplay.textContent = instrument;
            dropdown.classList.remove('active');
        });

        tickerList.appendChild(li);
    });

    // Populate Simulation Ticker Dropdown
    const simTickerSelect = document.getElementById('sim-ticker-select');
    if (simTickerSelect) {
        Object.keys(dashboardData).forEach(instrument => {
            const option = document.createElement('option');
            const data = dashboardData[instrument];
            // Use ticker symbol if available, else instrument name
            const ticker = data[0].ticker || instrument;
            option.value = ticker;
            option.textContent = instrument; // Show full name in dropdown
            simTickerSelect.appendChild(option);
        });



        // Listen for change to update title
        simTickerSelect.addEventListener('change', (e) => {
            // Optional behavior
        });
    }

    // Independent logic for Modal Ticker Select
    const modalTickerSelect = document.getElementById('modal-ticker-select');
    if (modalTickerSelect) {
        // Clear existing options first to be safe
        modalTickerSelect.innerHTML = '';

        Object.keys(dashboardData).forEach(instrument => {
            const IsDataValid = dashboardData[instrument] && dashboardData[instrument].length > 0;
            if (IsDataValid) {
                const option = document.createElement('option');
                const data = dashboardData[instrument];
                const ticker = data[0].ticker || instrument;
                option.value = ticker;
                option.textContent = instrument;
                modalTickerSelect.appendChild(option);
            }
        });
    }

    // Search functionality
    const searchInput = document.getElementById('ticker-search');
    searchInput.addEventListener('input', (e) => {
        const searchTerm = e.target.value.toLowerCase().trim();
        const allTickers = document.querySelectorAll('#ticker-list li');

        allTickers.forEach(ticker => {
            const tickerName = ticker.textContent.toLowerCase();
            if (tickerName.includes(searchTerm)) {
                ticker.style.display = '';
            } else {
                ticker.style.display = 'none';
            }
        });
    });

    const formatNumber = (num, digits = 2) => {
        return new Intl.NumberFormat('fr-FR', {
            minimumFractionDigits: digits,
            maximumFractionDigits: digits
        }).format(num);
    };

    const formatPercent = (num) => {
        const value = num * 100;
        const formatted = formatNumber(value, 2) + '%';
        return value >= 0 ? `+${formatted}` : formatted;
    };

    const updateDashboard = (instrument) => {
        const data = dashboardData[instrument];
        if (!data || data.length === 0) return;

        const lastEntry = data[data.length - 1];

        // Update Header
        instrumentTitle.textContent = lastEntry.instrument;
        tickerBadge.textContent = lastEntry.ticker;
        lastDate.textContent = lastEntry.date;

        // Update Stats
        closePriceEl.textContent = formatNumber(lastEntry.close) + ' MAD';
        volumeEl.textContent = formatNumber(lastEntry.volume, 0);

        const ret1d = lastEntry.return_1d; // Fixed key
        return1dEl.textContent = formatPercent(ret1d);
        return1dEl.style.color = ret1d >= 0 ? 'var(--success)' : 'var(--danger)';

        vol5El.textContent = formatNumber(lastEntry.volatility_5, 4); // Fixed key

        // Update Indicators
        sma5El.textContent = formatNumber(lastEntry.ma_5) + ' MAD';
        sma10El.textContent = formatNumber(lastEntry.ma_50) + ' MAD'; // ma_50 since we don't have 10
        sma20El.textContent = formatNumber(lastEntry.ma_20) + ' MAD';

        vol10El.textContent = formatNumber(lastEntry.volatility_5, 4); // volatility_5 as fallback
        vol20El.textContent = formatNumber(lastEntry.volatility_20, 4);
        logRetEl.textContent = formatNumber(lastEntry.log_return_1d, 4);

        updateChart(data);
    };

    const updateChart = (data) => {
        const ctx = document.getElementById('priceChart').getContext('2d');

        const labels = data.map(d => d.date);
        const prices = data.map(d => d.close);
        const sma5 = data.map(d => d.ma_5);
        const sma20 = data.map(d => d.ma_20);

        if (priceChart) {
            priceChart.destroy();
        }

        priceChart = new Chart(ctx, {
            type: 'line',
            data: {
                labels: labels,
                datasets: [
                    {
                        label: 'Prix de Clôture',
                        data: prices,
                        borderColor: '#3b82f6',
                        backgroundColor: 'rgba(59, 130, 246, 0.1)',
                        fill: true,
                        tension: 0.4,
                        borderWidth: 3,
                        pointRadius: 4,
                        pointBackgroundColor: '#3b82f6'
                    },
                    {
                        label: 'SMA 5',
                        data: sma5,
                        borderColor: '#10b981',
                        borderDash: [5, 5],
                        borderWidth: 2,
                        pointRadius: 0,
                        fill: false,
                        tension: 0.4
                    },
                    {
                        label: 'SMA 20',
                        data: sma20,
                        borderColor: '#f59e0b',
                        borderDash: [5, 5],
                        borderWidth: 2,
                        pointRadius: 0,
                        fill: false,
                        tension: 0.4
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: {
                        position: 'top',
                        labels: {
                            color: '#94a3b8',
                            font: {
                                family: 'Inter'
                            }
                        }
                    },
                    tooltip: {
                        mode: 'index',
                        intersect: false,
                        backgroundColor: 'rgba(15, 23, 42, 0.9)',
                        titleColor: '#fff',
                        bodyColor: '#cbd5e1',
                        borderColor: 'rgba(255, 255, 255, 0.1)',
                        borderWidth: 1
                    }
                },
                scales: {
                    y: {
                        grid: {
                            color: 'rgba(255, 255, 255, 0.05)'
                        },
                        ticks: {
                            color: '#94a3b8',
                            callback: function (value) {
                                return value + ' MAD';
                            }
                        }
                    },
                    x: {
                        grid: {
                            display: false
                        },
                        ticks: {
                            color: '#94a3b8'
                        }
                    }
                },
                interaction: {
                    mode: 'nearest',
                    axis: 'x',
                    intersect: false
                }
            }
        });
    };

    // Initial load
    if (Object.keys(dashboardData).length > 0) {
        updateDashboard(Object.keys(dashboardData)[0]);
    }

    // Capital Modal Logic
    checkAuthCapital();

    // Dynamic Simulation Listener
    const runSimBtn = document.getElementById('run-sim-btn');
    if (runSimBtn) {
        runSimBtn.addEventListener('click', () => {
            const amount = parseFloat(document.getElementById('sim-amount-input').value);
            const days = parseInt(document.getElementById('sim-days-input').value);

            if (isNaN(amount) || amount <= 0) {
                alert("Veuillez entrer un montant valide.");
                return;
            }
            if (isNaN(days) || days <= 0) {
                alert("Veuillez entrer une durée valide.");
                return;
            }

            const tickerSelect = document.getElementById('sim-ticker-select');
            let selectedTicker = null;
            if (tickerSelect) {
                selectedTicker = tickerSelect.value;
            } else {
                selectedTicker = document.getElementById('selected-ticker').textContent.trim();
            }
            checkAuthCapital(amount, days, selectedTicker);
        });
    }

    // ==========================================
    // CHATBOT LOGIC
    // ==========================================
    const chatBtn = document.getElementById('chat-widget-btn');
    const chatWindow = document.getElementById('chat-window');
    const closeChatBtn = document.getElementById('close-chat');
    const sendChatBtn = document.getElementById('send-chat-btn');
    const chatInput = document.getElementById('chat-input');
    const chatMessages = document.getElementById('chat-messages');

    if (chatBtn && chatWindow) {
        // Toggle Chat
        chatBtn.addEventListener('click', () => {
            chatWindow.classList.remove('hidden');
        });

        closeChatBtn.addEventListener('click', () => {
            chatWindow.classList.add('hidden');
        });

        // Send Message Handler
        const handleSendMessage = async () => {
            const message = chatInput.value.trim();
            if (!message) return;

            // 1. Add User Message
            addMessage(message, 'user');
            chatInput.value = '';

            // 2. Show Typing Indicator
            const typingId = showTypingIndicator();

            try {
                // 3. Call Backend
                const response = await fetch('/chat/', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        message: message,
                        context: lastSimulationData
                    })
                });

                if (response.ok) {
                    const data = await response.json();
                    removeTypingIndicator(typingId);
                    addMessage(data.response, 'bot');
                } else {
                    removeTypingIndicator(typingId);
                    addMessage("Désolé, une erreur est survenue.", 'bot');
                }
            } catch (error) {
                console.error("Chat error:", error);
                removeTypingIndicator(typingId);
                addMessage("Erreur de connexion.", 'bot');
            }
        };

        sendChatBtn.addEventListener('click', handleSendMessage);
        chatInput.addEventListener('keypress', (e) => {
            if (e.key === 'Enter') handleSendMessage();
        });

        function addMessage(text, sender) {
            const div = document.createElement('div');
            div.classList.add('message', sender === 'user' ? 'user-message' : 'bot-message');

            // Simple parsing for bold textual response from Gemini
            const formattedText = text.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');
            div.innerHTML = formattedText;

            chatMessages.appendChild(div);
            chatMessages.scrollTop = chatMessages.scrollHeight;
        }

        function showTypingIndicator() {
            const id = 'typing-' + Date.now();
            const div = document.createElement('div');
            div.id = id;
            div.classList.add('typing-indicator');
            div.innerHTML = `
                <div class="typing-dot"></div>
                <div class="typing-dot"></div>
                <div class="typing-dot"></div>
            `;
            chatMessages.appendChild(div);
            chatMessages.scrollTop = chatMessages.scrollHeight;
            return id;
        }

        function removeTypingIndicator(id) {
            const el = document.getElementById(id);
            if (el) el.remove();
        }
    }
});

async function checkAuthCapital(amount = null, days = 30, ticker = null) {
    const token = localStorage.getItem("token");
    if (!token) return;

    // If ticker not passed, try to get from dropdown or current
    if (!ticker) {
        const tickerSelect = document.getElementById('sim-ticker-select');
        if (tickerSelect) ticker = tickerSelect.value;
    }

    try {
        let url = `/investment/simulate?days=${days}`;
        if (amount !== null) {
            url += `&amount=${amount}`;
        }
        if (ticker) {
            url += `&ticker=${ticker}`;
        }

        const response = await fetchWithAuth(url);
        if (response.ok) {
            const data = await response.json();
            console.log("Simulation Result:", data);

            const tickerSelect = document.getElementById('sim-ticker-select');
            const tickerName = tickerSelect ? tickerSelect.options[tickerSelect.selectedIndex].text : "";

            updateSimulationDisplay(data, tickerName);
        } else if (response.status === 400 && amount === null) {
            // Capital not set, only show modal if this was the automatic initial check
            showCapitalModal();
        }
    } catch (e) {
        console.error("Simulation check failed", e);
        if (amount !== null) { // Only alert if user explicitly requested simulation
            alert("Erreur de connexion au serveur de simulation. Veuillez vérifier si le serveur est en marche.");
        }
    }
}

function showCapitalModal() {
    const modal = document.getElementById('capital-modal');
    if (modal) modal.classList.add('active');
}

async function submitCapital() {
    const capitalInput = document.getElementById('initial-capital-input');
    const capital = parseFloat(capitalInput.value);

    // Get new inputs
    const tickerInput = document.getElementById('modal-ticker-select');
    const daysInput = document.getElementById('modal-days-input');

    const selectedTicker = tickerInput ? tickerInput.value : null;
    const selectedDays = daysInput ? parseInt(daysInput.value) : 30;

    if (!capital || capital <= 0) {
        alert("Veuillez entrer un montant valide.");
        return;
    }

    try {
        const response = await fetchWithAuth("/investment/capital", {
            method: "PUT",
            body: JSON.stringify({ initial_capital: capital })
        });

        if (response.ok) {
            document.getElementById('capital-modal').classList.remove('active');
            // Refresh simulation with user choices
            checkAuthCapital(capital, selectedDays, selectedTicker);

            // Also update the main simulation inputs to match
            if (document.getElementById('sim-amount-input')) document.getElementById('sim-amount-input').value = capital;
            if (document.getElementById('sim-days-input')) document.getElementById('sim-days-input').value = selectedDays;
            if (document.getElementById('sim-ticker-select') && selectedTicker) document.getElementById('sim-ticker-select').value = selectedTicker;

        } else {
            alert("Erreur lors de la mise à jour du capital.");
        }
    } catch (e) {
        console.error(e);
        alert("Erreur de connexion.");
    }
}

function updateSimulationDisplay(data, tickerName = "") {
    console.log("updateSimulationDisplay called with data:", data);

    // 1. Get Elements
    const simCard = document.getElementById('simulation-card');
    const roiEl = document.getElementById('sim-roi');
    const finalEl = document.getElementById('sim-final');
    const profitEl = document.getElementById('sim-profit');
    const interpContainer = document.getElementById('sim-interpretation-container');
    const interpEl = document.getElementById('sim-interpretation');
    const pricePredEl = document.getElementById('sim-predicted-price');
    const recommendationEl = document.getElementById('sim-recommendation-text');
    const decisionBox = document.getElementById('sim-decision-box');

    // 2. Immediate Visibility Logic (Priority #1)
    if (simCard) {
        simCard.style.display = 'block';
        const titleEl = simCard.querySelector('h3');
        const tickerStr = tickerName ? ` - ${tickerName}` : "";
        if (titleEl) titleEl.textContent = `🚀 Simulation d'Investissement${tickerStr} (${data.duration_days} Jours)`;
    }

    if (interpContainer) {
        console.log("Forcing Interp Container Visibility");
        interpContainer.removeAttribute('hidden');
        interpContainer.style.setProperty('display', 'block', 'important');
        interpContainer.style.opacity = '1';
        interpContainer.style.visibility = 'visible';
    }

    // 3. Update Standard Stats
    if (roiEl) {
        roiEl.textContent = (data.roi_percentage >= 0 ? "+" : "") + data.roi_percentage.toFixed(2) + "%";
        roiEl.className = data.roi_percentage >= 0 ? "stat-value text-success" : "stat-value text-danger";
    }

    if (finalEl) finalEl.textContent = new Intl.NumberFormat('fr-FR').format(data.final_capital) + " MAD";

    const initial = data.final_capital / (1 + data.predicted_return);
    const profit = data.final_capital - initial;

    if (profitEl) {
        profitEl.textContent = (profit >= 0 ? "+" : "") + new Intl.NumberFormat('fr-FR').format(profit) + " MAD";
        profitEl.style.color = profit >= 0 ? "var(--success)" : "var(--danger)";
    }

    // 4. Update Recommendation & Interpretation
    if (interpContainer) {
        try {
            if (interpEl) {
                interpEl.textContent = data.interpretation || "Analyse indisponible";
            }

            if (pricePredEl && data.predicted_price != null) {
                pricePredEl.textContent = new Intl.NumberFormat('fr-FR', { minimumFractionDigits: 2 }).format(data.predicted_price) + " MAD";
            }

            if (recommendationEl && data.recommendation) {
                recommendationEl.textContent = data.recommendation;

                // Colors
                let color = "#1e293b"; // Dark text for light theme
                let accent = "var(--success)";

                if (data.recommendation.includes("OUI")) {
                    accent = "var(--success)";
                } else if (data.recommendation === "NON") {
                    accent = "var(--danger)";
                } else if (data.recommendation === "ATTENDRE") {
                    accent = "#f59e0b";
                }

                recommendationEl.style.color = accent;
                interpContainer.style.borderLeftColor = accent;
                if (decisionBox) decisionBox.style.borderColor = accent + "44";

                const icon = interpContainer.querySelector('i');
                if (icon) icon.style.color = accent;
            }
        } catch (err) {
            console.error("Error updating recommendation fields:", err);
        }

        if (typeof lucide !== 'undefined') {
            try { lucide.createIcons(); } catch (e) { }
        }
    }

    // 5. Save Context
    lastSimulationData = {
        roi: data.roi_percentage,
        final_capital: data.final_capital,
        days: data.duration_days,
        interpretation: data.interpretation,
        predicted_price: data.predicted_price,
        ticker: tickerName || "Instrument sélectionné"
    };
}

// ==========================================
// 6) PORTFOLIO HISTORY LOGIC
// ==========================================

const saveSimBtn = document.getElementById('save-simulation-btn');
const historyBody = document.getElementById('simulation-history-body');
const refreshHistoryBtn = document.getElementById('refresh-history-btn');

async function fetchHistory() {
    const token = localStorage.getItem('token');
    if (!token) return;
    try {
        const response = await fetch('/investment/simulations', {
            headers: { 'Authorization': `Bearer ${token}` }
        });
        if (response.ok) {
            const history = await response.json();
            renderHistory(history);
        }
    } catch (error) {
        console.error('Error fetching history:', error);
    }
}

function renderHistory(history) {
    if (!historyBody) return;
    if (history.length === 0) {
        historyBody.innerHTML = '<tr><td colspan="5" style="padding: 2rem; text-align: center; color: #64748b;">Aucune simulation enregistrée.</td></tr>';
        return;
    }

    historyBody.innerHTML = history.sort((a, b) => new Date(b.created_at) - new Date(a.created_at)).map(sim => `
        <tr style="border-bottom: 1px solid rgba(255,255,255,0.03); transition: background 0.2s; cursor: default;" onmouseover="this.style.background='rgba(255,255,255,0.02)'" onmouseout="this.style.background='transparent'">
            <td style="padding: 1rem; font-size: 0.85rem; color: #cbd5e1;">${new Date(sim.created_at).toLocaleDateString('fr-FR')}</td>
            <td style="padding: 1rem; font-size: 0.9rem; font-weight: 600;">${sim.ticker}</td>
            <td style="padding: 1rem; font-size: 0.9rem; font-family: 'Orbitron', sans-serif;">${new Intl.NumberFormat('fr-FR').format(sim.amount)} MAD</td>
            <td style="padding: 1rem; font-size: 0.9rem; font-weight: 600; color: ${sim.roi_percentage >= 0 ? 'var(--success)' : 'var(--danger)'}">
                ${sim.roi_percentage >= 0 ? '+' : ''}${sim.roi_percentage.toFixed(2)}%
            </td>
            <td style="padding: 1rem; font-size: 0.9rem; font-family: 'Orbitron', sans-serif; font-weight: bold; color: #60a5fa;">
                ${new Intl.NumberFormat('fr-FR').format(sim.final_capital)} MAD
            </td>
        </tr>
    `).join('');
}

if (saveSimBtn) {
    saveSimBtn.addEventListener('click', async () => {
        const token = localStorage.getItem('token');
        if (!lastSimulationData || !token) {
            alert("Veuillez d'abord lancer une simulation.");
            return;
        }

        const initial = lastSimulationData.final_capital / (1 + (lastSimulationData.roi / 100));

        const payload = {
            ticker: lastSimulationData.ticker,
            amount: initial,
            days: lastSimulationData.days,
            roi_percentage: lastSimulationData.roi,
            final_capital: lastSimulationData.final_capital,
            predicted_price: lastSimulationData.predicted_price,
            interpretation: lastSimulationData.interpretation
        };

        try {
            const response = await fetch('/investment/simulations', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                    'Authorization': `Bearer ${token}`
                },
                body: JSON.stringify(payload)
            });

            if (response.ok) {
                saveSimBtn.innerHTML = '<i data-lucide="check" style="width: 18px; height: 18px; margin-right: 0.5rem;"></i> Sauvegardé !';
                saveSimBtn.style.background = 'var(--success)';
                setTimeout(() => {
                    saveSimBtn.innerHTML = '<i data-lucide="save" style="width: 18px; height: 18px; margin-right: 0.5rem;"></i> Sauvegarder dans mon Portfolio';
                    saveSimBtn.style.background = 'linear-gradient(135deg, #3b82f6, #2563eb)';
                    if (typeof lucide !== 'undefined') lucide.createIcons();
                }, 2000);
                fetchHistory();
            }
        } catch (error) {
            console.error('Error saving simulation:', error);
        }
    });
}

if (refreshHistoryBtn) {
    refreshHistoryBtn.addEventListener('click', () => {
        fetchHistory();
    });
}

// Initial fetch if user is logged in
if (localStorage.getItem('token')) {
    fetchHistory();
}
