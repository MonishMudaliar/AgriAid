// dashboard.js

document.addEventListener('DOMContentLoaded', () => {
    // 1. Initialize User Profile in Navbar (Reuse logic basically)
    const username = localStorage.getItem('username');
    const role = localStorage.getItem('role') || 'User';

    if (username) {
        // Update Navbar
        const navUserSection = document.getElementById('nav-user-section');
        if (navUserSection) {
            navUserSection.innerHTML = `
                <div class="user-profile-info">
                    <span class="profile-icon">👤</span>
                    <span class="profile-name">${username}</span>
                </div>
                <button onclick="logout()" class="btn-logout">Logout 🚪</button>
            `;
        }

        // Update Dashboard Header
        const userDisplayName = document.getElementById('user-display-name');
        const userRoleBadge = document.getElementById('user-role-badge');
        
        if (userDisplayName) userDisplayName.innerText = username;
        if (userRoleBadge) userRoleBadge.innerText = role.charAt(0).toUpperCase() + role.slice(1);
    }

    // 2. Fetch User Listings
    console.log("Fetching listings for:", username);
    fetchUserListings();
});

function logout() {
    if (confirm("Are you sure you want to logout?")) {
        localStorage.clear();
        window.location.href = '/';
    }
}

// Log to verify script load
console.log("Dashboard script loaded");

// ==========================================
// 1. FETCH & DISPLAY LISTINGS
// ==========================================
async function fetchUserListings() {
    const username = localStorage.getItem('username');
    const role = localStorage.getItem('role') || 'user';
    const grid = document.getElementById('my-listings');

    try {
        const response = await fetch(`/api/marketplace/my-list?username=${username}`, {
            method: 'GET',
            headers: { 'Content-Type': 'application/json' }
        });

        const products = await response.json();

        if (products.length === 0) {
            grid.innerHTML = `
                <div style="grid-column: 1/-1; text-align: center; padding: 60px; background: rgba(74, 124, 89, 0.1); border-radius: 15px; border: 2px dashed rgba(74, 124, 89, 0.3);">
                    <div style="font-size: 3rem; margin-bottom: 15px;">🍃</div>
                    <h3 style="color: #b6f5b6; margin-bottom: 10px;">No listings yet</h3>
                    <p style="color: #9fbfb0;">Start by adding your crops, fertilizers, or equipment!</p>
                </div>
            `;
            return;
        }

        grid.innerHTML = products.map(item => `
            <div class="listing-card">
                <div class="listing-header">
                    <span class="listing-badge">${item.category} • ${item.mode}</span>
                    <span style="color: #9fbfb0; font-size: 0.9rem;">${new Date(item.created_at).toLocaleDateString()}</span>
                </div>
                
                <h3 style="color: white; margin-bottom: 8px; font-size: 1.3rem;">${item.name}</h3>
                <div class="listing-price">₹${item.price}</div>
                
                <p style="color: #c8e6c9; font-size: 0.95rem; margin-bottom: 15px; line-height: 1.4;">
                    ${item.description.substring(0, 80)}${item.description.length > 80 ? '...' : ''}
                </p>
                
                <div style="background: rgba(0,0,0,0.2); padding: 8px 12px; border-radius: 8px; margin-bottom: 5px; font-size: 0.9rem;">
                    <span style="color: #6b9c7a;">Quantity:</span> <span style="color: white;">${item.quantity}</span>
                </div>

                <div class="listing-actions">
                    <button onclick="editItem('${item._id}')" class="action-btn btn-edit">✏️ Edit</button>
                    <button onclick="deleteItem('${item._id}')" class="action-btn btn-delete">🗑️ Delete</button>
                </div>
            </div>
        `).join('');

    } catch (error) {
        console.error("Error fetching listings:", error);
        grid.innerHTML = '<p style="color: #e74c3c;">Error loading your listings. Please try again later.</p>';
    }
}

// ==========================================
// 2. MODAL LOGIC
// ==========================================
const modal = document.getElementById('itemModal');
const itemForm = document.getElementById('itemForm');

function openAddModal() {
    console.log("Opening add modal");
    document.getElementById('modalTitle').innerText = "Add New Listing";
    document.getElementById('itemId').value = ""; // Clear ID for new item
    itemForm.reset();
    modal.style.display = 'flex';
}

function closeModal() {
    modal.style.display = 'none';
}

// Close modal if clicking outside
window.onclick = function (event) {
    if (event.target == modal) {
        closeModal();
    }
}

// ==========================================
// 3. ADD / UPDATE ITEM
// ==========================================
itemForm.addEventListener('submit', async (e) => {
    e.preventDefault();

    const itemId = document.getElementById('itemId').value;
    const isEdit = !!itemId;

    const formData = {
        name: document.getElementById('itemName').value,
        price: parseFloat(document.getElementById('itemPrice').value),
        category: document.getElementById('itemCategory').value,
        mode: document.getElementById('itemMode').value,
        quantity: document.getElementById('itemQuantity').value,
        description: document.getElementById('itemDesc').value,
        username: localStorage.getItem('username'),
        role: localStorage.getItem('role') || 'user'
    };

    const url = isEdit
        ? `/api/marketplace/update/${itemId}`
        : '/api/marketplace/add';

    const method = isEdit ? 'PUT' : 'POST';

    try {
        const response = await fetch(url, {
            method: method,
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(formData)
        });

        const result = await response.json();

        if (response.ok) {
            alert(result.message);
            closeModal();
            fetchUserListings(); // Refresh list
        } else {
            alert(result.message || "Operation failed");
        }

    } catch (error) {
        console.error("Error submitting form:", error);
        alert("Something went wrong");
    }
});

// ==========================================
// 4. DELETE ITEM
// ==========================================
async function deleteItem(id) {
    if (!confirm("Are you sure you want to delete this listing?")) return;

    try {
        const response = await fetch(`/api/marketplace/delete/${id}`, {
            method: 'DELETE',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                username: localStorage.getItem('username'),
                role: localStorage.getItem('role') || 'user'
            })
        });

        const result = await response.json();

        if (response.ok) {
            alert(result.message);
            fetchUserListings(); // Refresh list
        } else {
            alert(result.message);
        }

    } catch (error) {
        console.error("Error deleting item:", error);
        alert("Error deleting item");
    }
}

// ==========================================
// 5. EDIT PRE-FILL (Fetch Current Data)
// ==========================================
// Note: In a real app we might fetch specific item details from server.
// For now, we'll just implement a basic edit that needs re-population or we fetch all again.
// To keep it simple, we will just set the ID and let user re-enter or we find from DOM.
// Better approach: We passed ID, let's filter from the current list (client-side) to pre-fill.

// We need to store the fetched products globally to access them for editing.
// Let's refactor fetchUserListings slightly to store data.
let currentUserProducts = [];

// Monkey-patch fetchUserListings to save state
const originalFetch = fetchUserListings;
fetchUserListings = async function () {
    const username = localStorage.getItem('username');
    try {
        const response = await fetch(`/api/marketplace/my-list?username=${username}`);
        currentUserProducts = await response.json();

        // Use the same rendering logic
        const grid = document.getElementById('my-listings');
        if (currentUserProducts.length === 0) {
            grid.innerHTML = `
                <div style="grid-column: 1/-1; text-align: center; padding: 60px; background: rgba(74, 124, 89, 0.1); border-radius: 15px; border: 2px dashed rgba(74, 124, 89, 0.3);">
                    <div style="font-size: 3rem; margin-bottom: 15px;">🍃</div>
                    <h3 style="color: #b6f5b6; margin-bottom: 10px;">No listings yet</h3>
                    <p style="color: #9fbfb0;">Start by adding your crops, fertilizers, or equipment!</p>
                </div>
            `;
            return;
        }

        grid.innerHTML = currentUserProducts.map(item => `
            <div class="listing-card">
                <div class="listing-header">
                    <span class="listing-badge">${item.category} • ${item.mode}</span>
                    <span style="color: #9fbfb0; font-size: 0.9rem;">${new Date(item.created_at).toLocaleDateString()}</span>
                </div>
                
                <h3 style="color: white; margin-bottom: 8px; font-size: 1.3rem;">${item.name}</h3>
                <div class="listing-price">₹${item.price}</div>
                
                <p style="color: #c8e6c9; font-size: 0.95rem; margin-bottom: 15px; line-height: 1.4;">
                    ${item.description.substring(0, 80)}${item.description.length > 80 ? '...' : ''}
                </p>
                
                <div style="background: rgba(0,0,0,0.2); padding: 8px 12px; border-radius: 8px; margin-bottom: 5px; font-size: 0.9rem;">
                    <span style="color: #6b9c7a;">Quantity:</span> <span style="color: white;">${item.quantity}</span>
                </div>

                <div class="listing-actions">
                    <button onclick="editItem('${item._id}')" class="action-btn btn-edit">✏️ Edit</button>
                    <button onclick="deleteItem('${item._id}')" class="action-btn btn-delete">🗑️ Delete</button>
                </div>
            </div>
        `).join('');

    } catch (error) {
        console.error(error);
    }
}

function editItem(id) {
    const item = currentUserProducts.find(p => p._id === id);
    if (!item) return;

    document.getElementById('modalTitle').innerText = "Edit Listing";
    document.getElementById('itemId').value = item._id;

    document.getElementById('itemName').value = item.name;
    document.getElementById('itemPrice').value = item.price;
    document.getElementById('itemCategory').value = item.category;
    document.getElementById('itemMode').value = item.mode;
    document.getElementById('itemQuantity').value = item.quantity;
    document.getElementById('itemDesc').value = item.description;

    modal.style.display = 'flex';
}
