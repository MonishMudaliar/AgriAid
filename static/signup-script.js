// Signup Page JavaScript - Multi-step form with OTP verification

// State management
const state = {
    username: '',
    mobile: '',
    otp: '',
    currentStep: 'initial', // 'initial', 'details', 'otp'
    modalStatus: 'closed', // 'closed', 'loading', 'error', 'success'
    otpSent: false
};

// DOM Elements
const elements = {
    loginBtn: document.getElementById('login-btn'),
    signupBtn: document.getElementById('signup-btn'),
    usernameInput: document.getElementById('username-input'),
    mobileInput: document.getElementById('mobile-input'),
    otpInput: document.getElementById('otp-input'),
    usernameInputWrap: document.getElementById('username-input-wrap'),
    mobileInputWrap: document.getElementById('mobile-input-wrap'),
    mobileAction: document.getElementById('mobile-action'),
    mobileSubmitBtn: document.getElementById('mobile-submit-btn'),
    detailsSubmitWrap: document.getElementById('details-submit-wrap'),
    detailsSubmitBtn: document.getElementById('details-submit-btn'),
    otpInputWrap: document.getElementById('otp-input-wrap'),
    otpAction: document.getElementById('otp-action'),
    otpSubmitBtn: document.getElementById('otp-submit-btn'),
    resendOtpBtn: document.getElementById('resend-otp-btn'),
    stepInitial: document.getElementById('step-initial'),
    stepDetails: document.getElementById('step-details'),
    stepOtp: document.getElementById('step-otp'),
    form: document.getElementById('signup-form'),
    formFieldset: document.getElementById('form-fieldset'),
    modal: document.getElementById('modal'),
    modalContentInner: document.getElementById('modal-content-inner'),
    modalClose: document.getElementById('modal-close'),
    detailsBackBtn: document.getElementById('details-back-btn'),
    otpBackBtn: document.getElementById('otp-back-btn'),
    confettiCanvas: document.getElementById('confetti-canvas')
};

// Validation functions
function isValidUsername(username) {
    return username.trim().length >= 3 && /^[a-zA-Z0-9_]+$/.test(username);
}

function isValidMobile(mobile) {
    return /^[0-9]{10}$/.test(mobile);
}

function isValidOTP(otp) {
    return /^[0-9]{6}$/.test(otp);
}

// Step management
function showStep(step) {
    // Hide all steps
    elements.stepInitial.classList.remove('active');
    elements.stepDetails.classList.remove('active');
    elements.stepOtp.classList.remove('active');
    
    // Hide all inputs
    elements.usernameInputWrap.style.display = 'none';
    elements.mobileInputWrap.style.display = 'none';
    elements.otpInputWrap.style.display = 'none';
    elements.detailsBackBtn.style.display = 'none';
    elements.detailsSubmitWrap.style.display = 'none';
    elements.otpBackBtn.style.display = 'none';
    document.getElementById('otp-resend').style.display = 'none';
    
    // Show current step
    if (step === 'initial') {
        elements.stepInitial.classList.add('active');
    } else if (step === 'details') {
        elements.stepDetails.classList.add('active');
        elements.usernameInputWrap.style.display = 'block';
        elements.mobileInputWrap.style.display = 'block';
        elements.detailsBackBtn.style.display = 'block';
        // Update submit button visibility
        updateDetailsSubmitButton();
        // Focus username input after animation
        setTimeout(() => {
            elements.usernameInput.focus();
        }, 500);
    } else if (step === 'otp') {
        elements.stepOtp.classList.add('active');
        elements.usernameInputWrap.style.display = 'block';
        elements.mobileInputWrap.style.display = 'block';
        elements.otpInputWrap.style.display = 'block';
        elements.otpBackBtn.style.display = 'block';
        document.getElementById('otp-resend').style.display = 'block';
        // Focus OTP input after animation
        setTimeout(() => {
            elements.otpInput.focus();
        }, 500);
    }
    
    state.currentStep = step;
}

// Update mobile input UI
function updateMobileUI() {
    const isValid = isValidMobile(state.mobile);
    
    if (isValid) {
        elements.mobileAction.style.display = 'block';
        elements.mobileAction.classList.add('show');
    } else {
        elements.mobileAction.style.display = 'none';
        elements.mobileAction.classList.remove('show');
    }
    
    // Update submit button visibility
    updateDetailsSubmitButton();
}

// Update details submit button visibility
function updateDetailsSubmitButton() {
    const usernameValid = isValidUsername(state.username);
    const mobileValid = isValidMobile(state.mobile);
    
    if (state.currentStep === 'details' && usernameValid && mobileValid) {
        elements.detailsSubmitWrap.style.display = 'block';
    } else {
        elements.detailsSubmitWrap.style.display = 'none';
    }
}

// Update OTP input UI
function updateOTPUI() {
    const isValid = isValidOTP(state.otp);
    
    if (isValid) {
        elements.otpAction.style.display = 'block';
        elements.otpAction.classList.add('show');
    } else {
        elements.otpAction.style.display = 'none';
        elements.otpAction.classList.remove('show');
    }
}

// Go back to previous step
function goBack() {
    if (state.currentStep === 'otp') {
        state.otp = '';
        elements.otpInput.value = '';
        updateOTPUI();
        showStep('details');
    } else if (state.currentStep === 'details') {
        state.username = '';
        state.mobile = '';
        elements.usernameInput.value = '';
        elements.mobileInput.value = '';
        updateMobileUI();
        showStep('initial');
    }
}

// Confetti effect
function fireConfetti() {
    if (typeof confetti !== 'undefined' && confetti) {
        try {
            const defaults = {
                startVelocity: 30,
                spread: 360,
                ticks: 60,
                zIndex: 100
            };
            const particleCount = 50;
            
            confetti({
                ...defaults,
                particleCount,
                origin: { x: 0, y: 1 },
                angle: 60
            });
            
            confetti({
                ...defaults,
                particleCount,
                origin: { x: 1, y: 1 },
                angle: 120
            });
        } catch (e) {
            console.log('Confetti not available:', e);
        }
    }
}

// Modal management
const modalSteps = [
    { message: "Sending OTP...", icon: "loader" },
    { message: "Verifying OTP...", icon: "loader" },
    { message: "Creating account...", icon: "loader" },
    { message: "Welcome Aboard!", icon: "success" }
];

let currentModalStep = 0;
let modalInterval = null;

function showModal(status, errorMessage = '') {
    state.modalStatus = status;
    elements.modal.style.display = 'flex';
    elements.modalClose.style.display = status === 'error' || status === 'success' ? 'block' : 'none';
    
    if (status === 'loading') {
        currentModalStep = 0;
        updateModalContent();
        modalInterval = setInterval(() => {
            currentModalStep++;
            if (currentModalStep < modalSteps.length - 1) {
                updateModalContent();
            } else {
                clearInterval(modalInterval);
                fireConfetti();
                state.modalStatus = 'success';
                updateModalContent();
                elements.modalClose.style.display = 'block';
            }
        }, 1500);
    } else if (status === 'error') {
        elements.modalContentInner.innerHTML = `
            <svg class="modal-icon" width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="hsl(0, 84%, 60%)" stroke-width="2">
                <circle cx="12" cy="12" r="10"></circle>
                <line x1="12" y1="8" x2="12" y2="12"></line>
                <line x1="12" y1="16" x2="12.01" y2="16"></line>
            </svg>
            <p class="modal-message">${errorMessage}</p>
            <div class="glass-button-wrap">
                <div class="glass-button-shadow"></div>
                <button class="glass-button glass-button-sm" id="modal-try-again-btn">
                    <span class="glass-button-text">Try Again</span>
                </button>
            </div>
        `;
        // Add event listener for try again button
        setTimeout(() => {
            const tryAgainBtn = document.getElementById('modal-try-again-btn');
            if (tryAgainBtn) {
                tryAgainBtn.addEventListener('click', closeModal);
            }
        }, 100);
    } else if (status === 'success') {
        elements.modalContentInner.innerHTML = `
            <svg class="modal-icon" width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="hsl(142, 76%, 36%)" stroke-width="2">
                <path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"></path>
                <polyline points="22 4 12 14.01 9 11.01"></polyline>
            </svg>
            <p class="modal-message">${modalSteps[modalSteps.length - 1].message}</p>
        `;
    }
}

function updateModalContent() {
    const step = modalSteps[currentModalStep];
    if (step.icon === 'loader') {
        elements.modalContentInner.innerHTML = `
            <svg class="modal-icon modal-loader" width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="hsl(142, 76%, 36%)" stroke-width="2">
                <line x1="12" y1="2" x2="12" y2="6"></line>
                <line x1="12" y1="18" x2="12" y2="22"></line>
                <line x1="4.93" y1="4.93" x2="7.76" y2="7.76"></line>
                <line x1="16.24" y1="16.24" x2="19.07" y2="19.07"></line>
                <line x1="2" y1="12" x2="6" y2="12"></line>
                <line x1="18" y1="12" x2="22" y2="12"></line>
                <line x1="4.93" y1="19.07" x2="7.76" y2="16.24"></line>
                <line x1="16.24" y1="7.76" x2="19.07" y2="4.93"></line>
            </svg>
            <p class="modal-message">${step.message}</p>
        `;
    }
}

function closeModal() {
    state.modalStatus = 'closed';
    elements.modal.style.display = 'none';
    if (modalInterval) {
        clearInterval(modalInterval);
        modalInterval = null;
    }
}

// Make closeModal globally accessible
window.closeModal = closeModal;

// Send OTP
async function sendOTP() {
    if (!isValidUsername(state.username) || !isValidMobile(state.mobile)) {
        showModal('error', 'Please enter valid username and mobile number');
        return false;
    }

    try {
        const response = await fetch('/api/send-otp', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                username: state.username,
                mobile: state.mobile
            })
        });

        const data = await response.json();
        
        if (response.ok && data.success) {
            state.otpSent = true;
            return true;
        } else {
            showModal('error', data.message || 'Failed to send OTP. Please try again.');
            return false;
        }
    } catch (error) {
        console.error('Error sending OTP:', error);
        showModal('error', 'Network error. Please check your connection and try again.');
        return false;
    }
}

// Verify OTP
async function verifyOTP() {
    if (!isValidOTP(state.otp)) {
        showModal('error', 'Please enter a valid 6-digit OTP');
        return false;
    }

    try {
        const response = await fetch('/api/verify-otp', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                username: state.username,
                mobile: state.mobile,
                otp: state.otp
            })
        });

        const data = await response.json();
        
        if (response.ok && data.success) {
            return true;
        } else {
            showModal('error', data.message || 'Invalid OTP. Please try again.');
            return false;
        }
    } catch (error) {
        console.error('Error verifying OTP:', error);
        showModal('error', 'Network error. Please check your connection and try again.');
        return false;
    }
}

// Handle mobile submit
async function handleMobileSubmit(e) {
    e.preventDefault();
    
    if (state.modalStatus !== 'closed' || state.currentStep !== 'details') {
        return;
    }

    if (!isValidUsername(state.username)) {
        showModal('error', 'Username must be at least 3 characters and contain only letters, numbers, and underscores');
        return;
    }

    if (!isValidMobile(state.mobile)) {
        showModal('error', 'Please enter a valid 10-digit mobile number');
        return;
    }

    // Disable form
    elements.formFieldset.disabled = true;
    
    // Show loading modal
    showModal('loading');
    
    // Send OTP
    const otpSent = await sendOTP();
    
    // Re-enable form
    elements.formFieldset.disabled = false;
    
    if (otpSent) {
        closeModal();
        showStep('otp');
    }
}

// Handle form submission (OTP verification)
async function handleSubmit(e) {
    e.preventDefault();
    
    if (state.modalStatus !== 'closed' || state.currentStep !== 'otp') {
        return;
    }

    // Disable form
    elements.formFieldset.disabled = true;
    
    // Show loading modal
    showModal('loading');
    
    // Verify OTP
    const verified = await verifyOTP();
    
    if (verified) {
        // Success - show success message and redirect
        fireConfetti();
        showModal('success');
        // Automatically redirect after showing success message
        setTimeout(() => {
            window.location.href = '/';
        }, 2000); // 2 seconds to show success message
    } else {
        // Re-enable form on error
        elements.formFieldset.disabled = false;
    }
}

// Event Listeners
elements.loginBtn.addEventListener('click', () => {
    window.location.href = '/login';
});

elements.signupBtn.addEventListener('click', () => {
    showStep('details');
});

elements.usernameInput.addEventListener('input', (e) => {
    state.username = e.target.value;
    updateDetailsSubmitButton();
});

elements.mobileInput.addEventListener('input', (e) => {
    // Only allow numbers
    e.target.value = e.target.value.replace(/[^0-9]/g, '');
    state.mobile = e.target.value;
    updateMobileUI();
});

elements.mobileInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && isValidMobile(state.mobile) && isValidUsername(state.username)) {
        e.preventDefault();
        handleMobileSubmit(e);
    }
});

elements.mobileSubmitBtn.addEventListener('click', handleMobileSubmit);
elements.detailsSubmitBtn.addEventListener('click', handleMobileSubmit);

elements.otpInput.addEventListener('input', (e) => {
    // Only allow numbers
    e.target.value = e.target.value.replace(/[^0-9]/g, '');
    state.otp = e.target.value;
    updateOTPUI();
});

elements.otpInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && isValidOTP(state.otp)) {
        e.preventDefault();
        handleSubmit(e);
    }
});

elements.resendOtpBtn.addEventListener('click', async () => {
    if (!state.otpSent) return;
    
    elements.resendOtpBtn.disabled = true;
    elements.resendOtpBtn.textContent = 'Sending...';
    
    const otpSent = await sendOTP();
    
    if (otpSent) {
        elements.resendOtpBtn.textContent = 'OTP Sent!';
        setTimeout(() => {
            elements.resendOtpBtn.textContent = 'Resend OTP';
            elements.resendOtpBtn.disabled = false;
        }, 2000);
    } else {
        elements.resendOtpBtn.textContent = 'Resend OTP';
        elements.resendOtpBtn.disabled = false;
    }
});

elements.form.addEventListener('submit', handleSubmit);

elements.modalClose.addEventListener('click', closeModal);

elements.detailsBackBtn.addEventListener('click', (e) => {
    e.preventDefault();
    goBack();
});

elements.otpBackBtn.addEventListener('click', (e) => {
    e.preventDefault();
    goBack();
});

// Close modal on background click
elements.modal.addEventListener('click', (e) => {
    if (e.target === elements.modal && (state.modalStatus === 'error' || state.modalStatus === 'success')) {
        closeModal();
    }
});

// Initialize
showStep('initial');
