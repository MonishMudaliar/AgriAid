function isValidUsername(username) {
    return username.trim().length >= 3 && /^[a-zA-Z0-9_]+$/.test(username);
}

function isStrongPassword(password) {
    return /^(?=.*[a-z])(?=.*[A-Z])(?=.*[\W_]).{8,}$/.test(password);
}

function toggleOrgFields() {
    const role = document.querySelector('input[name="role"]:checked').value;
    const orgFields = document.getElementById('org-fields');
    if (role === 'admin') {
        orgFields.style.display = 'block';
    } else {
        orgFields.style.display = 'none';
    }
}

document.getElementById('signup-form').addEventListener('submit', async (e) => {
    e.preventDefault();

    const username = document.getElementById('username-input').value;
    const password = document.getElementById('password-input').value;
    const role = document.querySelector('input[name="role"]:checked').value;

    if (!isValidUsername(username)) {
        alert("Invalid username");
        return;
    }

    if (!isStrongPassword(password)) {
        alert("Weak password");
        return;
    }

    let body = { name: username, username, password };

    // Organization specific validation and data
    if (role === 'admin') {
        const contact = document.getElementById('contact-input').value;
        const address = document.getElementById('address-input').value;
        const pincode = document.getElementById('pincode-input').value;

        if (!/^\d{10}$/.test(contact)) {
            alert("Please enter a valid 10-digit contact number");
            return;
        }
        if (!address.trim()) {
            alert("Address is required for organizations");
            return;
        }
        if (!/^\d{6}$/.test(pincode)) {
            alert("Please enter a valid 6-digit pincode");
            return;
        }

        body = {
            name: username,
            username,
            email: `${username}@organization.com`, // Dummy email generation
            password,
            contact_number: contact,
            address: address,
            pincode: pincode
        };
    }

    const endpoint =
        role === 'admin'
            ? '/api/admin/signup'
            : '/api/user/signup';

    const response = await fetch(endpoint, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body)
    });

    const data = await response.json();

    if (!response.ok) {
        alert(data.message);
        return;
    }

    alert("Signup successful!");
    window.location.href = '/login';
});
