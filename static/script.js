// Global variables - Now using separate HTML files
let currentPage = 'home';

// Page navigation functions - Removed since using separate files
// Navigation is now handled by HTML href links

// Crop Recommendation - Event listener is now added in DOMContentLoaded

function displayCropResults(result) {
    const resultsDiv = document.getElementById('crop-results');
    resultsDiv.style.display = 'block';

    const confidencePercentage = (result.prediction_confidence * 100).toFixed(1);

    resultsDiv.innerHTML = `
        <div style="background: linear-gradient(145deg, rgba(26, 26, 26, 0.95) 0%, rgba(45, 74, 62, 0.95) 100%); border: 2px solid rgba(74, 124, 89, 0.4); border-radius: 16px; padding: 28px;">
            <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 10px; color: #9FE29F; font-weight: 700; font-size: 1.5rem;">
                <span style=\"font-size: 1.8rem;\">🌿</span> Recommended Crop
            </div>
            <div style="font-size: 2rem; color: #b6f5b6; font-weight: 800; margin-bottom: 8px;">${result.predicted_crop}</div>
            <div style="color: #6b9c7a; margin-bottom: 12px;">Confidence: ${confidencePercentage}%</div>
            <div style="color: #c8e6c9;">Based on your soil and environmental conditions, this crop is most suitable for cultivation.</div>
        </div>
    `;
}

// Weather functions - Revised Flow
async function initializeWeatherPage() {
    const dateDisplay = document.getElementById('current-date-display');
    if (dateDisplay) {
        const now = new Date();
        dateDisplay.textContent = now.toLocaleDateString('en-US', {
            weekday: 'long',
            year: 'numeric',
            month: 'long',
            day: 'numeric'
        });
    }

    await loadCities();

    // Add event listener for city change
    const citySelect = document.getElementById('city-select');
    if (citySelect) {
        citySelect.addEventListener('change', function () {
            const selectedCity = this.value;
            if (selectedCity) {
                fetchCityForecast(selectedCity);
            }
        });
    }
}

async function loadCities() {
    try {
        const response = await fetch('/api/cities');
        const data = await response.json();

        const citySelect = document.getElementById('city-select');
        if (citySelect && data.cities) {
            // Clear existing options except first
            citySelect.innerHTML = '<option value="" disabled selected>-- Choose a City --</option>';

            data.cities.forEach(city => {
                const option = document.createElement('option');
                option.value = city;
                option.textContent = city;
                citySelect.appendChild(option);
            });
        }
    } catch (error) {
        console.error('Error loading cities:', error);
    }
}

async function fetchCityForecast(city) {
    const loadingDiv = document.getElementById('weather-loading');
    const forecastDiv = document.getElementById('weather-forecast');
    const gridDiv = document.getElementById('forecast-grid');
    const cityNameSpan = document.getElementById('forecast-city-name');

    // UI State: Loading
    if (loadingDiv) loadingDiv.style.display = 'block';
    if (forecastDiv) forecastDiv.style.display = 'none';

    try {
        const response = await fetch('/api/predict-weather', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ city: city })
        });

        const data = await response.json();

        if (data.error) {
            throw new Error(data.error);
        }

        // UI State: Success
        if (loadingDiv) loadingDiv.style.display = 'none';
        if (forecastDiv) forecastDiv.style.display = 'block';
        if (cityNameSpan) cityNameSpan.textContent = `for ${data.city}`;

        // Render Forecast
        if (gridDiv && data.forecast) {
            let html = '';
            data.forecast.forEach(day => {
                const dateObj = new Date(day.date);
                const dayName = dateObj.toLocaleDateString('en-US', { weekday: 'short' });
                const dateStr = dateObj.toLocaleDateString('en-US', { month: 'short', day: 'numeric' });

                // Determine icon (simple logic)
                let icon = '🌤️';
                const cond = (day.weather_condition || '').toLowerCase();
                if (cond.includes('rain')) icon = '🌧️';
                else if (cond.includes('cloud')) icon = '☁️';
                else if (cond.includes('clear') || cond.includes('sun')) icon = '☀️';
                else if (cond.includes('storm')) icon = '⛈️';

                html += `
                    <div class="weather-card" style="text-align: center;">
                        <div style="background: rgba(107, 156, 122, 0.2); padding: 5px 10px; border-radius: 10px; display: inline-block; margin-bottom: 10px; font-weight: bold; color: #9FE29F;">
                            ${dayName}, ${dateStr}
                        </div>
                        <div style="font-size: 3rem; margin: 10px 0;">${icon}</div>
                        <div style="font-size: 1.2rem; font-weight: bold; color: white; margin-bottom: 5px;">${day.weather_condition}</div>
                        
                        <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-top: 15px; font-size: 0.9rem; color: #c8e6c9;">
                            <div style="background: rgba(0,0,0,0.2); padding: 8px; border-radius: 8px;">
                                <div>🌡️ Temp</div>
                                <div style="font-weight: bold; color: #fff;">${day.avg_temp}°C</div>
                            </div>
                            <div style="background: rgba(0,0,0,0.2); padding: 8px; border-radius: 8px;">
                                <div>💧 Hum</div>
                                <div style="font-weight: bold; color: #fff;">${day.avg_humidity}%</div>
                            </div>
                            <div style="background: rgba(0,0,0,0.2); padding: 8px; border-radius: 8px;">
                                <div>💨 Wind</div>
                                <div style="font-weight: bold; color: #fff;">${day.wind_speed} <small>km/h</small></div>
                            </div>
                            <!-- You can add pressure or other fields if needed, layout permits -->
                        </div>
                    </div>
                `;
            });
            gridDiv.innerHTML = html;
        }

    } catch (error) {
        console.error('Forecast Error:', error);
        if (loadingDiv) loadingDiv.style.display = 'none';
        alert("Failed to load forecast: " + error.message);
    }
}

// Market functions
async function fetchMarketData() {
    try {
        const response = await fetch('/api/market-trends');
        const data = await response.json();
        displayMarketData(data);
    } catch (error) {
        console.error('Error:', error);
        document.getElementById('market-tbody').innerHTML = '<tr><td colspan="4" style="color: #e74c3c; text-align: center;">Error loading market data</td></tr>';
    }
}

function displayMarketData(data) {
    const tbody = document.getElementById('market-tbody');
    const lastUpdated = document.getElementById('last-updated');
    const insightsGrid = document.getElementById('insights-grid');

    // Update last updated time
    lastUpdated.textContent = `Last updated: ${new Date(data.last_updated).toLocaleString()}`;

    // Market table
    let tableHTML = '';
    data.trends.forEach(trend => {
        const trendColor = trend.trend === 'Rising' ? '#27ae60' : trend.trend === 'Falling' ? '#e74c3c' : '#f39c12';
        const demandColor = trend.demand === 'High' ? '#27ae60' : trend.demand === 'Medium' ? '#f39c12' : '#e74c3c';

        tableHTML += `
            <tr>
                <td>${trend.crop}</td>
                <td><strong>₹${trend.price}</strong></td>
                <td style="color: ${trendColor};">${trend.trend}</td>
                <td style="color: ${demandColor};">${trend.demand}</td>
            </tr>
        `;
    });
    tbody.innerHTML = tableHTML;

    // Market insights
    let insightsHTML = '';
    data.trends.forEach(trend => {
        if (trend.trend === 'Rising') {
            insightsHTML += `
                <div style="background: rgba(39, 174, 96, 0.1); padding: 20px; border-radius: 15px; border: 2px solid rgba(39, 174, 96, 0.3);">
                    <h4 style="color: #27ae60;">📈 ${trend.crop} - Rising Trend</h4>
                    <p style="color: #c8e6c9;">Good time to sell ${trend.crop.toLowerCase()} at current prices.</p>
                </div>
            `;
        } else if (trend.trend === 'Falling') {
            insightsHTML += `
                <div style="background: rgba(231, 76, 60, 0.1); padding: 20px; border-radius: 15px; border: 2px solid rgba(231, 76, 60, 0.3);">
                    <h4 style="color: #e74c3c;">📉 ${trend.crop} - Falling Trend</h4>
                    <p style="color: #c8e6c9;">Consider holding ${trend.crop.toLowerCase()} or selling at better prices.</p>
                </div>
            `;
        }
    });
    insightsGrid.innerHTML = insightsHTML;
}

// E-commerce functions
function toggleAddProductForm() {
    const form = document.getElementById('add-product-form');
    const btn = document.getElementById('add-product-btn');

    if (form.style.display === 'none') {
        form.style.display = 'block';
        btn.textContent = '❌ Cancel';
    } else {
        form.style.display = 'none';
        btn.textContent = '➕ Add New Product';
    }
}

async function fetchProducts() {
    try {
        const response = await fetch('/api/products');
        const data = await response.json();
        displayProducts(data.products);
    } catch (error) {
        console.error('Error:', error);
        document.getElementById('products-grid').innerHTML = '<p style="color: #e74c3c;">Error loading products</p>';
    }
}

function displayProducts(products) {
    const productsGrid = document.getElementById('products-grid');
    const productsCount = document.getElementById('products-count');

    productsCount.textContent = products.length;

    let productsHTML = '';
    products.forEach(product => {
        productsHTML += `
            <div class="product-card">
                <h3>${product.name}</h3>
                <div class="product-price">₹${product.price}</div>
                <div class="product-details">
                    <p><strong>Seller:</strong> ${product.seller}</p>
                    <p><strong>Quantity:</strong> ${product.quantity}</p>
                    <p><strong>Location:</strong> ${product.location}</p>
                </div>
            </div>
        `;
    });
    productsGrid.innerHTML = productsHTML;
}

// Add product form submission - Event listener is now added in DOMContentLoaded

// Chatbot functions
function toggleChatbot() {
    const chatbotWindow = document.getElementById('chatbot-window');
    if (chatbotWindow.style.display === 'none') {
        chatbotWindow.style.display = 'flex';
    } else {
        chatbotWindow.style.display = 'none';
    }
}

function handleChatbotKeyPress(event) {
    if (event.key === 'Enter') {
        sendChatMessage();
    }
}

async function sendChatMessage() {
    const input = document.getElementById('chatbot-input');
    const message = input.value.trim();
    if (!message) return;

    // Show user message and clear input
    addUserMessage(message);
    input.value = '';

    // Show typing indicator
    const typingId = addTypingIndicator();

    try {
        const response = await fetch('/api/chatbot', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ message: message })
        });

        const data = await response.json();
        removeTypingIndicator(typingId);

        if (data.response) {
            addBotMessage(data.response);
        } else {
            addBotMessage("Sorry, I couldn't process your question. Please try again.");
        }
    } catch (error) {
        removeTypingIndicator(typingId);
        console.error('Chatbot error:', error);
        addBotMessage("I'm having trouble connecting right now. Please try again in a moment.");
    }
}

function addUserMessage(message) {
    const messagesDiv = document.getElementById('chatbot-messages');
    const messageDiv = document.createElement('div');
    messageDiv.className = 'message user-message';
    messageDiv.textContent = message;
    messagesDiv.appendChild(messageDiv);
    messagesDiv.scrollTop = messagesDiv.scrollHeight;
}

function addBotMessage(message) {
    const messagesDiv = document.getElementById('chatbot-messages');
    const messageDiv = document.createElement('div');
    messageDiv.className = 'message bot-message';
    messageDiv.textContent = message;
    messagesDiv.appendChild(messageDiv);
    messagesDiv.scrollTop = messagesDiv.scrollHeight;
}

function addTypingIndicator() {
    const messagesDiv = document.getElementById('chatbot-messages');
    const typingDiv = document.createElement('div');
    const typingId = 'typing-' + Date.now();
    typingDiv.id = typingId;
    typingDiv.className = 'message bot-message typing-indicator';
    typingDiv.innerHTML = '<span class="dot"></span><span class="dot"></span><span class="dot"></span>';
    messagesDiv.appendChild(typingDiv);
    messagesDiv.scrollTop = messagesDiv.scrollHeight;
    return typingId;
}

function removeTypingIndicator(typingId) {
    const el = document.getElementById(typingId);
    if (el) el.remove();
}

// Initialize page
document.addEventListener('DOMContentLoaded', function () {
    console.log('AgriAid+ loaded successfully!');

    // Check if we're on a page that needs data loading
    if (document.getElementById('crop-form')) {
        console.log('Crop recommendation page loaded');
        // Add event listener for crop form
        document.getElementById('crop-form').addEventListener('submit', async function (e) {
            e.preventDefault();

            const formData = new FormData(e.target);
            const data = {
                N: parseInt(formData.get('N')),
                P: parseInt(formData.get('P')),
                K: parseInt(formData.get('K')),
                ph: parseFloat(formData.get('ph')),
                rainfall: parseFloat(formData.get('rainfall')),
                model_choice: formData.get('model_choice')
            };

            try {
                const response = await fetch('/api/crop-recommendation', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json',
                    },
                    body: JSON.stringify(data)
                });

                const result = await response.json();
                displayCropResults(result);
            } catch (error) {
                console.error('Error:', error);
                alert('Error getting crop recommendation. Please try again.');
            }
        });
    }
    // Nakshatra page handler
    if (document.getElementById('nakshatra-results')) {
        console.log('Nakshatra page loaded');
    }
    if (document.getElementById('city-select')) {
        console.log('Weather page loaded with revised flow');
        initializeWeatherPage();
    }
    if (document.getElementById('market-results')) {
        console.log('Market page loaded');
        fetchMarketData();
    }
    if (document.getElementById('products-results')) {
        console.log('E-commerce page loaded');
        fetchProducts();

        // Add event listener for add product form
        document.getElementById('add-product-form').addEventListener('submit', async function (e) {
            e.preventDefault();

            const product = {
                name: document.getElementById('product-name').value,
                price: parseInt(document.getElementById('product-price').value),
                seller: document.getElementById('product-seller').value,
                quantity: document.getElementById('product-quantity').value,
                location: document.getElementById('product-location').value
            };

            try {
                const response = await fetch('/api/products', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json',
                    },
                    body: JSON.stringify(product)
                });

                const result = await response.json();
                if (result.message) {
                    alert('Product added successfully!');
                    this.reset();
                    toggleAddProductForm();
                    fetchProducts();
                }
            } catch (error) {
                console.error('Error:', error);
                alert('Error adding product. Please try again.');
            }
        });
    }

    // Fertilizer recommendation handler
    const fertBtn = document.getElementById('fertilizer-btn');
    if (fertBtn) {
        fertBtn.addEventListener('click', async function (e) {
            e.preventDefault();

            // Show loading state
            const fertResults = document.getElementById('fertilizer-results');
            fertResults.style.display = 'block';
            fertResults.innerHTML = `
                <div style="background: linear-gradient(145deg, rgba(26, 26, 26, 0.95) 0%, rgba(45, 74, 62, 0.95) 100%); border: 2px solid rgba(74, 124, 89, 0.4); border-radius: 16px; padding: 28px; text-align: center;">
                    <div style="margin-bottom: 15px; color: #98B6FF; font-weight: 700; font-size: 1.2rem;">
                        <span style=\"font-size: 1.5rem;\">⏳</span> Processing your request...
                    </div>
                    <div style="color: #c8e6c9;">Analyzing soil parameters and crop requirements...</div>
                </div>
            `;

            // Get form values
            const soilColor = document.getElementById('soilColor').value.toLowerCase(); // Convert to lowercase
            const nitrogen = parseFloat(document.getElementById('fN').value);
            const phosphorus = parseFloat(document.getElementById('fP').value);
            const potassium = parseFloat(document.getElementById('fK').value);
            const pH = parseFloat(document.getElementById('fpH').value);
            const rainfall = parseFloat(document.getElementById('fRain').value);
            const temperature = parseFloat(document.getElementById('fTemp').value);
            const crop = document.getElementById('fCrop').value.toLowerCase(); // Convert to lowercase

            // Prepare data for API
            const data = {
                "Soil_color": soilColor,
                "Nitrogen": nitrogen,
                "Phosphorus": phosphorus,
                "Potassium": potassium,
                "pH": pH,
                "Rainfall": rainfall,
                "Temperature": temperature,
                "Crop": crop
            };

            try {
                // Call the fertilizer prediction API
                const response = await fetch('/predict', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json',
                    },
                    body: JSON.stringify(data)
                });

                if (!response.ok) {
                    const errorData = await response.json();
                    throw new Error(errorData.message || 'Error predicting fertilizer');
                }

                const result = await response.json();
                displayFertilizerResults(result);

            } catch (error) {
                console.error('Error:', error);
                fertResults.innerHTML = `
                    <div style="background: linear-gradient(145deg, rgba(26, 26, 26, 0.95) 0%, rgba(45, 74, 62, 0.95) 100%); border: 2px solid rgba(231, 76, 60, 0.4); border-radius: 16px; padding: 28px;">
                        <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 10px; color: #e74c3c; font-weight: 700; font-size: 1.5rem;">
                            <span style=\"font-size: 1.8rem;\">⚠️</span> Error
                        </div>
                        <div style="color: #e8f5e8; margin-bottom: 8px;">${error.message}</div>
                        <div style="color: #c8e6c9; font-size: 0.9rem;">
                            Please check your inputs and try again. Make sure all values are within acceptable ranges.
                            <br>If the problem persists, the model might not recognize some input values.
                        </div>
                    </div>
                `;
            }
        });
    }

    // Function to display fertilizer prediction results
    function displayFertilizerResults(result) {
        const fertResults = document.getElementById('fertilizer-results');

        fertResults.innerHTML = `
            <div style="background: linear-gradient(145deg, rgba(26, 26, 26, 0.95) 0%, rgba(45, 74, 62, 0.95) 100%); border: 2px solid rgba(74, 124, 89, 0.4); border-radius: 16px; padding: 28px;">
                <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 10px; color: #98B6FF; font-weight: 700; font-size: 1.5rem;">
                    <span style=\"font-size: 1.8rem;\">🧪</span> Recommended Fertilizer
                </div>
                <div style="font-size: 2rem; color: #B4C9FF; font-weight: 800; margin-bottom: 8px;">${result.predicted_fertilizer}</div>
                <div style="color: #c8e6c9; margin-bottom: 15px;">${result.explanation}</div>
                <div style="color: #6b9c7a; font-size: 0.9rem; border-top: 1px solid rgba(74, 124, 89, 0.3); padding-top: 15px; margin-top: 10px;">
                    Based on ML model analysis of your soil parameters and crop requirements.
                </div>
            </div>
        `;
    }
});

// Nakshatra API caller with validation and error handling
async function getNakshatra() {
    const resultsDiv = document.getElementById('nakshatra-results');
    if (!resultsDiv) return;

    const dateInput = document.getElementById('nakshatra-date');
    const date = dateInput ? dateInput.value : '';

    if (!date) {
        resultsDiv.style.display = 'block';
        resultsDiv.innerHTML = `
            <div style="background: linear-gradient(145deg, rgba(26, 26, 26, 0.95) 0%, rgba(231, 76, 60, 0.15) 100%); border: 2px solid rgba(231, 76, 60, 0.4); border-radius: 16px; padding: 28px;">
                <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 10px; color: #e74c3c; font-weight: 700; font-size: 1.2rem;">
                    <span style=\"font-size: 1.5rem;\">⚠️</span> Please select a date
                </div>
                <div style="color: #e8f5e8;">A date in YYYY-MM-DD format is required.</div>
            </div>
        `;
        return;
    }

    // Loading state
    resultsDiv.style.display = 'block';
    resultsDiv.innerHTML = `
        <div style="background: linear-gradient(145deg, rgba(26, 26, 26, 0.95) 0%, rgba(45, 74, 62, 0.95) 100%); border: 2px solid rgba(74, 124, 89, 0.4); border-radius: 16px; padding: 28px; text-align: center;">
            <div style="margin-bottom: 15px; color: #98B6FF; font-weight: 700; font-size: 1.2rem;">
                <span style=\"font-size: 1.5rem;\">⏳</span> Calculating Nakshatra...
            </div>
            <div style="color: #c8e6c9;">Please wait a moment.</div>
        </div>
    `;

    try {
        const response = await fetch('/nakshatra', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ date })
        });

        const data = await response.json();

        if (!response.ok) {
            const message = data && data.message ? data.message : 'Unexpected error';
            throw new Error(message);
        }

        const crops = Array.isArray(data.Recommended_Crops) ? data.Recommended_Crops.join(', ') : '';

        resultsDiv.innerHTML = `
            <div style="background: linear-gradient(145deg, rgba(26, 26, 26, 0.95) 0%, rgba(45, 74, 62, 0.95) 100%); border: 2px solid rgba(74, 124, 89, 0.4); border-radius: 16px; padding: 28px;">
                <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 10px; color: #9FE29F; font-weight: 700; font-size: 1.5rem;">
                    <span style=\"font-size: 1.8rem;\">🌙</span> Nakshatra Result
                </div>
                <div style="font-size: 1.6rem; color: #b6f5b6; font-weight: 700; margin-bottom: 8px;">${data.Nakshatra_Name}</div>
                <div style="color: #c8e6c9; margin-bottom: 12px;">${data.Nakshatra_Details}</div>
                <div style="color: #6b9c7a; margin-bottom: 6px;">Rating: <strong>${data.Rating} / 5</strong></div>
                <div style="color: #c8e6c9;">Recommended Crops: <strong>${crops}</strong></div>
            </div>
        `;
    } catch (error) {
        console.error('Error:', error);
        resultsDiv.innerHTML = `
            <div style="background: linear-gradient(145deg, rgba(26, 26, 26, 0.95) 0%, rgba(231, 76, 60, 0.15) 100%); border: 2px solid rgba(231, 76, 60, 0.4); border-radius: 16px; padding: 28px;">
                <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 10px; color: #e74c3c; font-weight: 700; font-size: 1.5rem;">
                    <span style=\"font-size: 1.8rem;\">⚠️</span> Error
                </div>
                <div style="color: #e8f5e8;">${error.message}</div>
            </div>
        `;
    }
}
