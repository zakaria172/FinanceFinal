const API_URL = ""; // Relative path since served from same origin

document.addEventListener('DOMContentLoaded', () => {
    const authForm = document.getElementById('auth-form');
    const emailGroup = document.getElementById('email-group');
    const emailInput = document.getElementById('email');
    const submitBtn = document.getElementById('submit-btn');
    const toggleBtn = document.getElementById('toggle-btn');
    const toggleText = document.getElementById('toggle-text');
    const errorMsg = document.getElementById('error-msg');

    // Auth state (null = login, 'register' = register)
    let mode = 'login';

    // If we are on the login page
    if (authForm) {
        toggleBtn.addEventListener('click', () => {
            if (mode === 'login') {
                mode = 'register';
                emailGroup.style.display = 'block';
                emailInput.required = true;
                submitBtn.querySelector('span').textContent = "S'inscrire";
                toggleText.textContent = "Déjà un compte ?";
                toggleBtn.textContent = "Se connecter";
                document.title = "Inscription - FinPredict";
            } else {
                mode = 'login';
                emailGroup.style.display = 'none';
                emailInput.required = false;
                submitBtn.querySelector('span').textContent = "Se connecter";
                toggleText.textContent = "Pas encore de compte ?";
                toggleBtn.textContent = "S'inscrire";
                document.title = "Connexion - FinPredict";
            }
            errorMsg.style.display = 'none';
        });

        authForm.addEventListener('submit', async (e) => {
            e.preventDefault();
            errorMsg.style.display = 'none';
            const username = document.getElementById('username').value;
            const password = document.getElementById('password').value;
            const email = document.getElementById('email').value;

            try {
                if (mode === 'login') {
                    // Login
                    const formData = new FormData();
                    formData.append('username', username);
                    formData.append('password', password);

                    const response = await fetch(`${API_URL}/token`, {
                        method: 'POST',
                        body: formData
                    });

                    if (!response.ok) {
                        throw new Error('Login failed');
                    }

                    const data = await response.json();
                    localStorage.setItem('token', data.access_token);
                    window.location.href = '/';
                } else {
                    // Register
                    const response = await fetch(`${API_URL}/register`, {
                        method: 'POST',
                        headers: {
                            'Content-Type': 'application/json'
                        },
                        body: JSON.stringify({
                            username: username,
                            email: email,
                            password: password
                        })
                    });

                    if (!response.ok) {
                        const errData = await response.json();
                        throw new Error(errData.detail || 'Registration failed');
                    }

                    // Auto login after register
                    const formData = new FormData();
                    formData.append('username', username);
                    formData.append('password', password);
                    const loginResp = await fetch(`${API_URL}/token`, {
                        method: 'POST',
                        body: formData
                    });
                    if (!loginResp.ok) throw new Error('Auto-login failed');
                    const data = await loginResp.json();
                    localStorage.setItem('token', data.access_token);
                    window.location.href = '/';
                }
            } catch (err) {
                errorMsg.textContent = err.message === 'Login failed' ? 'Identifiants incorrects' : err.message;
                errorMsg.style.display = 'block';
            }
        });
    }
});

// Function to check auth (used by index.html)
function checkAuth() {
    const token = localStorage.getItem('token');
    if (!token) {
        window.location.href = '/login.html';
        return;
    }

    // Optional: Verify token validity with backend
    // For now, we just rely on presence. 401 on API calls would trigger logout.

    // Start inactivity tracker
    startInactivityTracker();
}

function startInactivityTracker() {
    let inactivityTimer;

    function resetTimer() {
        if (inactivityTimer) clearTimeout(inactivityTimer);
        // Set timeout to 1 minute (60000 ms)
        inactivityTimer = setTimeout(() => {
            console.log("Session timed out due to inactivity");
            logout();
        }, 240000);
    }

    // Events to monitor
    const events = ['mousemove', 'keypress', 'click', 'scroll', 'touchstart'];

    events.forEach(event => {
        window.addEventListener(event, resetTimer, true);
    });

    // Initial start
    resetTimer();
}

function logout() {
    localStorage.removeItem('token');
    window.location.href = '/login.html';
}
