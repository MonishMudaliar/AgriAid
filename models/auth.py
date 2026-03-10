from database.mongo import mongo
from datetime import datetime

# ===============================
# USER AUTH
# ===============================

def create_user(name, username, password):
    # Check if username already exists
    if mongo.db.user_signup.find_one({"username": username}):
        return False
        
    mongo.db.user_signup.insert_one({
        "name": name,
        "username": username,
        "password": password,
        "created_at": datetime.utcnow()
    })
    return True

def user_login(username, password):
    user = mongo.db.user_signup.find_one({
        "username": username
    })

    if user and user["password"] == password:
        return user
    return None

# ===============================
# ORGANIZATION / ADMIN AUTH
# ===============================

def create_organization(name, username, email, password, contact_number=None, address=None, pincode=None):
    # Check if username already exists in organizations or users
    if mongo.db.organizations.find_one({"username": username}) or mongo.db.user_signup.find_one({"username": username}):
        return False
        
    mongo.db.organizations.insert_one({
        "name": name,
        "username": username,
        "email": email,
        "password": password,
        "contact_number": contact_number,
        "address": address,
        "pincode": pincode,
        "role": "admin", # Explicitly set role
        "created_at": datetime.utcnow()
    })
    return True

def organization_login(username, password, contact_number=None, location=None):
    org = mongo.db.organizations.find_one({
        "username": username
    })

    if not org:
        return None

    # Plain-text password comparison
    if org["password"] == password:
        update_fields = {}
        if contact_number:
            update_fields["contact_number"] = contact_number
        if location:
            update_fields["address"] = location # User might provide location during login to update
            
        if update_fields:
            mongo.db.organizations.update_one(
                {"_id": org["_id"]},
                {"$set": update_fields}
            )
            org.update(update_fields)
            
        return org

    return None

def list_all_organizations():
    return list(mongo.db.organizations.find({}, {"_id": 0, "password": 0, "email": 0}))
