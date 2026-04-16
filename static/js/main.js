document.addEventListener('DOMContentLoaded', () => {
    const analyzeBtn = document.getElementById('analyze-btn');
    const commentInput = document.getElementById('comment-input');
    const resultsSection = document.getElementById('results');
    const toggleAdvanced = document.getElementById('toggle-advanced');
    const advancedGrid = document.getElementById('advanced-grid');

    // UI Elements
    const resLabel = document.getElementById('res-label');
    const resIcon = document.getElementById('res-icon');
    const resConfidence = document.getElementById('res-confidence');

    // Toggle Advanced Parameters
    toggleAdvanced.addEventListener('click', () => {
        advancedGrid.classList.toggle('hidden');
        toggleAdvanced.textContent = advancedGrid.classList.contains('hidden') 
            ? 'Advanced Parameters ▾' 
            : 'Advanced Parameters ▴';
    });

    // Handle Analysis
    analyzeBtn.addEventListener('click', async () => {
        const comment = commentInput.value.trim();
        if (!comment) {
            alert('Please enter a comment to analyze.');
            return;
        }

        // Show loading state
        analyzeBtn.querySelector('.btn-text').textContent = 'Analyzing...';
        analyzeBtn.querySelector('.loader').classList.remove('hidden');
        analyzeBtn.disabled = true;

        const payload = {
            comment: comment,
            upvote: parseInt(document.getElementById('upvote').value) || 0,
            downvote: parseInt(document.getElementById('downvote').value) || 0,
            race: document.getElementById('race').value,
            religion: document.getElementById('religion').value
        };

        try {
            const response = await fetch('/predict', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload)
            });

            const data = await response.json();

            if (response.ok) {
                displayResults(data);
            } else {
                alert('Error: ' + (data.error || 'Failed to get prediction'));
            }
        } catch (error) {
            console.error('Fetch error:', error);
            alert('Server error. Make sure the backend is running and the model is trained.');
        } finally {
            // Reset button state
            analyzeBtn.querySelector('.btn-text').textContent = 'Run Analysis';
            analyzeBtn.querySelector('.loader').classList.add('hidden');
            analyzeBtn.disabled = false;
        }
    });

    function displayResults(data) {
        resultsSection.classList.remove('hidden');
        
        // Update header
        resLabel.textContent = data.label;
        resIcon.textContent = data.icon;
        
        // Find max probability for confidence
        const maxProb = Math.max(...data.probabilities);
        resConfidence.textContent = Math.round(maxProb * 100) + '%';
        resConfidence.style.color = data.color;

        // Update bars
        data.probabilities.forEach((prob, index) => {
            const percent = Math.round(prob * 100) + '%';
            document.getElementById(`prob-${index}`).textContent = percent;
            document.getElementById(`fill-${index}`).style.width = percent;
        });

        // Scroll into view
        resultsSection.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }
});
