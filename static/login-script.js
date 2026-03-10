function isStrongPassword(password) {
    return /^(?=.*[a-z])(?=.*[A-Z])(?=.*[\W_]).{8,}$/.test(password);
}

function isValidUsername(username) {
    return username.trim().length >= 3;
}

function toggleLoginOrgFields() {
    const role = document.querySelector('input[name="role"]:checked').value;
    const orgFields = document.getElementById('login-org-fields');
    if (role === 'admin') {
        orgFields.style.display = 'block';
    } else {
        orgFields.style.display = 'none';
    }
}

document.getElementById('login-form').addEventListener('submit', async (e) => {
    e.preventDefault();

    const username = document.getElementById('login-username').value;
    const password = document.getElementById('login-password').value;
    const role = document.querySelector('input[name="role"]:checked').value;

    if (!isValidUsername(username) || !isStrongPassword(password)) {
        alert("Invalid credentials format");
        return;
    }

    const endpoint =
        role === 'admin'
            ? '/api/admin/login'
            : '/api/user/login';

    const loginData = { username, password };

    // Perform minimal validation and attach data if Organization
    if (role === 'admin') {
        const contact = document.getElementById('login-contact').value;
        const location = document.getElementById('login-location').value;

        // Note: You requested these to be "asked", implying they might be required or at least captured.
        // We will send them to the backend to update the record.
        if (contact) loginData.contact_number = contact;
        if (location) loginData.location = location;
    }

    const response = await fetch(endpoint, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(loginData)
    });

    const data = await response.json();

    if (!response.ok) {
        alert(data.message);
        return;
    }

    alert("Login successful!");

    // Store user session data
    localStorage.setItem('isLoggedIn', 'true');
    localStorage.setItem('username', username);
    localStorage.setItem('role', role);

    // update nav immediately (in case the homepage caches)
    try { checkLoginState(); } catch {}

    // redirect to dashboard for convenience
    window.location.href = '/dashboard';
});
