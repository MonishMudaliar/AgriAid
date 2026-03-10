from database.mongo import mongo
from app import app

with app.app_context():
    db = mongo.db
    print("collections:", db.list_collection_names())
    for name in db.list_collection_names():
        print(name, db[name].count_documents({}))
    
    # display few user documents
    if 'user_signup' in db.list_collection_names():
        print('\nusers:')
        for u in db.user_signup.find():
            print(u)

