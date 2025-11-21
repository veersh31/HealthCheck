// Enhanced Twitter Misinformation Detector - Content Script
// Handles tweets, replies, quotes, retweets, and threads

const CONFIG = {
    API_URL: 'http://localhost:5001/predict',
    CACHE_SIZE: 200,
    CACHE_EXPIRY: 3600000, // 1 hour
    RETRY_ATTEMPTS: 3,
    RETRY_DELAY: 1000,
    CONFIDENCE_THRESHOLD: 0.67,
    DEBOUNCE_DELAY: 300
};

// Enhanced cache with expiry
class AnalysisCache {
    constructor(maxSize = CONFIG.CACHE_SIZE) {
        this.cache = new Map();
        this.maxSize = maxSize;
    }

    set(key, value) {
        if (this.cache.size >= this.maxSize) {
            const firstKey = this.cache.keys().next().value;
            this.cache.delete(firstKey);
        }
        this.cache.set(key, {
            value,
            timestamp: Date.now()
        });
    }

    get(key) {
        const item = this.cache.get(key);
        if (!item) return null;

        if (Date.now() - item.timestamp > CONFIG.CACHE_EXPIRY) {
            this.cache.delete(key);
            return null;
        }

        return item.value;
    }

    clear() {
        this.cache.clear();
    }
}

const analysisCache = new AnalysisCache();
const processedTweets = new Set();

// Utility functions
function debounce(func, wait) {
    let timeout;
    return function executedFunction(...args) {
        const later = () => {
            clearTimeout(timeout);
            func(...args);
        };
        clearTimeout(timeout);
        timeout = setTimeout(later, wait);
    };
}

async function retryWithBackoff(fn, retries = CONFIG.RETRY_ATTEMPTS) {
    for (let i = 0; i < retries; i++) {
        try {
            return await fn();
        } catch (error) {
            if (i === retries - 1) throw error;
            await new Promise(resolve => setTimeout(resolve, CONFIG.RETRY_DELAY * Math.pow(2, i)));
        }
    }
}

// Extract tweet information
function extractTweetData(tweetElement) {
    try {
        const tweetTextElement = tweetElement.querySelector('[data-testid="tweetText"]');
        if (!tweetTextElement) return null;

        const tweetText = tweetTextElement.innerText;
        const tweetId = tweetElement.getAttribute('data-tweet-id') ||
                       generateTweetId(tweetText);

        // Extract author info
        const authorElement = tweetElement.querySelector('[data-testid="User-Name"]');
        const authorInfo = authorElement ? {
            name: authorElement.innerText.split('\n')[0] || 'Unknown',
            handle: authorElement.querySelector('span')?.innerText || '',
            verified: !!tweetElement.querySelector('[data-testid="icon-verified"]')
        } : { name: 'Unknown', handle: '', verified: false };

        // Detect tweet type
        const tweetType = detectTweetType(tweetElement);

        // Extract engagement metrics
        const metrics = extractMetrics(tweetElement);

        return {
            id: tweetId,
            text: tweetText,
            author: authorInfo,
            type: tweetType,
            metrics,
            element: tweetElement
        };
    } catch (error) {
        console.error('Error extracting tweet data:', error);
        return null;
    }
}

function generateTweetId(text) {
    let hash = 0;
    for (let i = 0; i < text.length; i++) {
        const char = text.charCodeAt(i);
        hash = ((hash << 5) - hash) + char;
        hash = hash & hash;
    }
    return Math.abs(hash).toString(36);
}

function detectTweetType(tweetElement) {
    // Check for retweet first (has specific indicator)
    const socialContext = tweetElement.querySelector('[data-testid="socialContext"]');
    if (socialContext?.innerText.includes('Retweeted') || socialContext?.innerText.includes('reposted')) {
        return 'retweet';
    }

    // Check if this is actually a reply by looking for "Replying to" text
    const replyingTo = tweetElement.querySelector('[data-testid="reply"]');
    if (replyingTo) {
        // Additional check: look for the blue "Replying to @username" text
        const hasReplyText = Array.from(tweetElement.querySelectorAll('span')).some(
            span => span.textContent.includes('Replying to')
        );
        if (hasReplyText) {
            return 'reply';
        }
    }

    // Check for quoted tweet
    if (tweetElement.querySelector('[data-testid="card.wrapper"]')) {
        return 'quoted';
    }

    // Check for long tweet (show more link)
    if (tweetElement.querySelector('[data-testid="tweet-text-show-more-link"]')) {
        return 'long';
    }

    return 'standard';
}

function extractMetrics(tweetElement) {
    const metrics = {
        replies: 0,
        retweets: 0,
        likes: 0,
        views: 0
    };

    try {
        const buttons = tweetElement.querySelectorAll('[role="group"] button');
        buttons.forEach((button, index) => {
            const text = button.getAttribute('aria-label') || '';
            const match = text.match(/(\d+)/);
            const count = match ? parseInt(match[1]) : 0;

            if (index === 0) metrics.replies = count;
            else if (index === 1) metrics.retweets = count;
            else if (index === 2) metrics.likes = count;
        });
    } catch (error) {
        console.log('Could not extract metrics:', error);
    }

    return metrics;
}

// Check if source is credible
function isCredibleSource(authorInfo) {
    const credibleSources = [
        { handle: '@US_FDA', name: 'U.S. FDA' },
        { handle: '@CDCgov', name: 'CDC' },
        { handle: '@WHO', name: 'WHO' },
        { handle: '@NIH', name: 'NIH' },
        { handle: '@HHSGov', name: 'HHS' },
        { handle: '@Surgeon_General', name: 'Surgeon General' }
    ];

    return credibleSources.some(source =>
        (authorInfo.handle.includes(source.handle) ||
         authorInfo.name.includes(source.name)) &&
        authorInfo.verified
    );
}

// API call with retry logic
async function analyzeTweet(tweetData) {
    const cachedResult = analysisCache.get(tweetData.id);
    if (cachedResult) {
        console.log('Using cached result for:', tweetData.id);
        return cachedResult;
    }

    // Check for credible sources
    if (isCredibleSource(tweetData.author)) {
        const result = {
            prediction: 'real',
            confidence: 0.95,
            explanation: [`Content from verified health authority: ${tweetData.author.name}`],
            isOpinion: false,
            source: 'credible_source'
        };
        analysisCache.set(tweetData.id, result);
        return result;
    }

    try {
        const result = await retryWithBackoff(async () => {
            const response = await fetch(CONFIG.API_URL, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    text: tweetData.text,
                    context: {
                        author: tweetData.author.name,
                        verified: tweetData.author.verified,
                        tweet_type: tweetData.type,
                        engagement: tweetData.metrics
                    }
                }),
                signal: AbortSignal.timeout(10000)
            });

            if (!response.ok) {
                throw new Error(`API error: ${response.status}`);
            }

            return await response.json();
        });

        analysisCache.set(tweetData.id, result);
        updateStats(result);
        return result;

    } catch (error) {
        console.error('Analysis failed:', error);
        return {
            prediction: 'error',
            confidence: 0,
            explanation: ['Unable to analyze. API unavailable or timeout.'],
            error: error.message
        };
    }
}

// Display result with enhanced UI
function displayResult(tweetData, result) {
    const existingBadge = tweetData.element.querySelector('.health-check-badge');
    if (existingBadge) existingBadge.remove();

    const badge = createBadge(result, tweetData);
    insertBadge(tweetData.element, badge);
}

function createBadge(result, tweetData) {
    const badge = document.createElement('div');
    badge.className = 'health-check-badge';
    badge.style.cssText = `
        margin: 12px 0;
        border-radius: 12px;
        overflow: hidden;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
        transition: all 0.3s ease;
        border: 2px solid ${getBorderColor(result)};
    `;

    const header = createHeader(result);
    const content = createContent(result, tweetData);

    badge.appendChild(header);
    badge.appendChild(content);

    return badge;
}

function getBorderColor(result) {
    if (result.prediction === 'error') return '#e0e0e0';
    if (result.prediction === 'non_covid') return '#2196F3';
    if (result.prediction === 'fake') return '#f44336';
    if (result.prediction === 'opinion' || result.isOpinion) return '#FF9800';
    return '#4CAF50';
}

function getBackgroundColor(result) {
    if (result.prediction === 'error') return '#f5f5f5';
    if (result.prediction === 'non_covid') return '#E3F2FD';
    if (result.prediction === 'fake') return '#FFEBEE';
    if (result.prediction === 'opinion' || result.isOpinion) return '#FFF3E0';
    return '#E8F5E9';
}

function createHeader(result) {
    const header = document.createElement('div');
    header.style.cssText = `
        padding: 12px 16px;
        background: ${getBackgroundColor(result)};
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-weight: 700;
        font-size: 15px;
    `;

    const title = getTitle(result);
    const confidence = Math.round((result.confidence || 0) * 100);
    const textColor = getHeaderTextColor(result);

    header.innerHTML = `
        <span style="display: flex; align-items: center; gap: 8px; color: ${textColor};">
            ${getIcon(result)}
            <span style="color: ${textColor};">${title}</span>
        </span>
        <span style="font-size: 13px; font-weight: 700; color: ${textColor};">${confidence}%</span>
    `;

    return header;
}

function getHeaderTextColor(result) {
    if (result.prediction === 'error') return '#5c5c5c';
    if (result.prediction === 'non_covid') return '#0d47a1';
    if (result.prediction === 'fake') return '#c62828';
    if (result.prediction === 'opinion' || result.isOpinion) return '#e65100';
    return '#1b5e20';
}

function getIcon(result) {
    if (result.prediction === 'error') return '⚠️';
    if (result.prediction === 'non_covid') return 'ℹ️';
    if (result.prediction === 'fake') return '🚨';
    if (result.prediction === 'opinion' || result.isOpinion) return '💭';
    return '✅';
}

function getTitle(result) {
    if (result.prediction === 'error') return 'Analysis Error';
    if (result.prediction === 'non_covid') return 'Not COVID-Related';
    if (result.prediction === 'fake') return 'Potential Misinformation';
    if (result.prediction === 'opinion' || result.isOpinion) return 'Opinion Content';
    return 'Likely Factual';
}

function createContent(result, tweetData) {
    const content = document.createElement('div');
    content.style.cssText = `
        padding: 12px 16px;
        background: white;
        font-size: 13px;
        line-height: 1.5;
        color: #0f1419;
    `;

    let html = '';

    // Confidence bar
    const confidence = Math.round((result.confidence || 0) * 100);
    html += `
        <div style="margin-bottom: 10px;">
            <div style="display: flex; justify-content: space-between; margin-bottom: 4px; color: #0f1419;">
                <span style="font-weight: 600; color: #0f1419;">Confidence</span>
                <span style="font-weight: 600; color: #0f1419;">${confidence}%</span>
            </div>
            <div style="background: #e0e0e0; height: 8px; border-radius: 4px; overflow: hidden;">
                <div style="
                    width: ${confidence}%;
                    height: 100%;
                    background: ${getConfidenceColor(confidence)};
                    transition: width 0.3s ease;
                "></div>
            </div>
        </div>
    `;

    // Explanation
    if (result.explanation && result.explanation.length > 0) {
        html += `<div style="margin-top: 12px;">`;
        html += `<strong style="color: #0f1419; font-size: 14px;">Analysis:</strong>`;
        html += `<ul style="margin: 8px 0; padding-left: 20px; color: #0f1419;">`;
        result.explanation.slice(0, 3).forEach(exp => {
            html += `<li style="margin: 5px 0; color: #0f1419;">${exp}</li>`;
        });
        html += `</ul></div>`;
    }

    // Tweet metadata
    if (tweetData.type !== 'standard') {
        html += `<div style="margin-top: 10px; padding: 10px; background: #f7f9f9; border-radius: 6px; font-size: 12px; color: #0f1419; border: 1px solid #e1e8ed;">
            <strong style="color: #0f1419;">Type:</strong> ${tweetData.type.charAt(0).toUpperCase() + tweetData.type.slice(1)}
        </div>`;
    }

    // Disclaimer
    html += `
        <div style="
            margin-top: 12px;
            padding: 10px;
            background: #fef9e7;
            border-radius: 6px;
            font-size: 12px;
            font-style: italic;
            color: #7d6608;
            border: 1px solid #f9e79f;
        ">
            ⚠️ Automated analysis. Verify from reliable sources.
        </div>
    `;

    content.innerHTML = html;
    return content;
}

function getConfidenceColor(confidence) {
    if (confidence >= 80) return '#4CAF50';
    if (confidence >= 60) return '#FF9800';
    return '#f44336';
}

function insertBadge(tweetElement, badge) {
    const tweetText = tweetElement.querySelector('[data-testid="tweetText"]');
    if (tweetText && tweetText.parentNode) {
        tweetText.parentNode.insertBefore(badge, tweetText.nextSibling);
    }
}

// Loading indicator
function showLoading(tweetElement) {
    const existing = tweetElement.querySelector('.health-check-loading');
    if (existing) return;

    const loader = document.createElement('div');
    loader.className = 'health-check-loading';
    loader.style.cssText = `
        margin: 10px 0;
        padding: 12px;
        background: #f5f8fa;
        border-radius: 8px;
        text-align: center;
        font-size: 13px;
        color: #657786;
    `;
    loader.innerHTML = `
        <div style="display: inline-block;">
            <span>Analyzing</span>
            <span class="dots">...</span>
        </div>
    `;

    const tweetText = tweetElement.querySelector('[data-testid="tweetText"]');
    if (tweetText && tweetText.parentNode) {
        tweetText.parentNode.insertBefore(loader, tweetText.nextSibling);
    }

    // Animate dots
    let dotCount = 0;
    const interval = setInterval(() => {
        const dotsEl = loader.querySelector('.dots');
        if (!dotsEl) {
            clearInterval(interval);
            return;
        }
        dotCount = (dotCount + 1) % 4;
        dotsEl.textContent = '.'.repeat(dotCount);
    }, 500);
}

function hideLoading(tweetElement) {
    const loader = tweetElement.querySelector('.health-check-loading');
    if (loader) loader.remove();
}

// Update statistics
function updateStats(result) {
    chrome.storage.local.get(['tweetsAnalyzed', 'misinfoDetected', 'opinionsDetected'], (data) => {
        chrome.storage.local.set({
            tweetsAnalyzed: (data.tweetsAnalyzed || 0) + 1,
            misinfoDetected: (data.misinfoDetected || 0) + (result.prediction === 'fake' ? 1 : 0),
            opinionsDetected: (data.opinionsDetected || 0) + (result.isOpinion ? 1 : 0)
        });
    });
}

// Process tweet
async function processTweet(tweetElement) {
    const tweetData = extractTweetData(tweetElement);
    if (!tweetData) return;

    if (processedTweets.has(tweetData.id)) return;
    processedTweets.add(tweetData.id);

    showLoading(tweetElement);

    try {
        const result = await analyzeTweet(tweetData);
        hideLoading(tweetElement);
        displayResult(tweetData, result);
    } catch (error) {
        console.error('Processing error:', error);
        hideLoading(tweetElement);
        displayResult(tweetData, {
            prediction: 'error',
            confidence: 0,
            explanation: ['Processing failed. Please try again.']
        });
    }
}

// Event handlers
const handleTweetClick = debounce((event) => {
    const tweetElement = event.target.closest('article[data-testid="tweet"]');
    if (!tweetElement) return;

    processTweet(tweetElement);
}, CONFIG.DEBOUNCE_DELAY);

// Observer for new tweets
const observer = new MutationObserver(debounce((mutations) => {
    const tweets = document.querySelectorAll('article[data-testid="tweet"]');
    tweets.forEach(tweet => {
        if (!tweet.hasAttribute('data-health-check-attached')) {
            tweet.setAttribute('data-health-check-attached', 'true');
        }
    });
}, CONFIG.DEBOUNCE_DELAY));

// Initialize
function initialize() {
    console.log('HealthCheck Extension Initialized');

    // Attach click handlers
    document.addEventListener('click', handleTweetClick);

    // Observe DOM changes
    observer.observe(document.body, {
        childList: true,
        subtree: true
    });

    // Load stored stats
    chrome.storage.local.get(['tweetsAnalyzed', 'misinfoDetected', 'opinionsDetected'], (data) => {
        console.log('Stats loaded:', data);
    });
}

// Start when DOM is ready
if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', initialize);
} else {
    initialize();
}

// Cleanup on unload
window.addEventListener('beforeunload', () => {
    observer.disconnect();
    document.removeEventListener('click', handleTweetClick);
});
