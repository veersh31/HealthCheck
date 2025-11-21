// Popup script for Tweet Misinformation Detector Extension

const CONFIDENCE_THRESHOLD = 0.67;

// Initialize storage with default values
chrome.storage.local.set({ confidenceThreshold: CONFIDENCE_THRESHOLD });

// Check API connection on popup load
document.addEventListener('DOMContentLoaded', function() {
    checkAPIConnection();
    updateStats();

    // Update stats every 2 seconds while popup is open
    setInterval(updateStats, 2000);
});

function checkAPIConnection() {
    const statusIndicator = document.getElementById('statusIndicator');
    const statusText = document.getElementById('statusText');

    fetch('http://localhost:5001/', {
        method: 'GET',
        signal: AbortSignal.timeout(3000)
    })
    .then(response => {
        if (response.ok) {
            statusIndicator.classList.remove('disconnected');
            statusIndicator.classList.add('connected');
            statusText.textContent = 'API Connected';
        } else {
            throw new Error('API not responding');
        }
    })
    .catch(error => {
        statusIndicator.classList.remove('connected');
        statusIndicator.classList.add('disconnected');
        statusText.textContent = 'API Disconnected';
    });
}

function updateStats() {
    chrome.storage.local.get(['tweetsAnalyzed', 'misinfoDetected', 'opinionsDetected'], function(data) {
        document.getElementById('tweetsAnalyzed').textContent = data.tweetsAnalyzed || 0;
        document.getElementById('misinfoDetected').textContent = data.misinfoDetected || 0;
        document.getElementById('opinionsDetected').textContent = data.opinionsDetected || 0;
    });
}
