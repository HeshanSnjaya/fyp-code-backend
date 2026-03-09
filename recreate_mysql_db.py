#!/usr/bin/env python3
"""
Recreate MySQL database with new schema for coding questions
"""

import sys
import pymysql
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from dotenv import load_dotenv
import os

load_dotenv()

def recreate_database():
    """Drop and recreate the database"""
    print("=" * 60)
    print("Recreating MySQL Database")
    print("=" * 60)
    
    # Parse DATABASE_URL
    db_url = os.getenv("DATABASE_URL", "")
    if "mysql" not in db_url:
        print("❌ Not configured for MySQL")
        return False
    
    # Extract connection details
    # mysql+pymysql://root:password@localhost:3306/code_evaluation
    parts = db_url.replace("mysql+pymysql://", "").split("@")
    user_pass = parts[0].split(":")
    host_db = parts[1].split("/")
    host_port = host_db[0].split(":")
    
    user = user_pass[0]
    password = user_pass[1] if len(user_pass) > 1 else ""
    host = host_port[0]
    port = int(host_port[1]) if len(host_port) > 1 else 3306
    database = host_db[1].split("?")[0] if len(host_db) > 1 else "code_evaluation"
    
    print(f"\n📋 Connecting to MySQL...")
    print(f"   Host: {host}:{port}")
    print(f"   User: {user}")
    print(f"   Database: {database}")
    
    try:
        # Connect without database
        connection = pymysql.connect(
            host=host,
            port=port,
            user=user,
            password=password
        )
        
        cursor = connection.cursor()
        
        # Drop database
        print(f"\n🗑️  Dropping existing database...")
        cursor.execute(f"DROP DATABASE IF EXISTS `{database}`")
        print(f"✓ Dropped '{database}'")
        
        # Create database
        print(f"\n📦 Creating new database...")
        cursor.execute(f"""
            CREATE DATABASE `{database}`
            CHARACTER SET utf8mb4
            COLLATE utf8mb4_unicode_ci
        """)
        print(f"✓ Created '{database}' with UTF-8 encoding")
        
        cursor.close()
        connection.close()
        
        print("\n" + "=" * 60)
        print("✅ Database recreated successfully!")
        print("=" * 60)
        print("\n📝 Next step:")
        print("   python seed_database.py")
        
        return True
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        return False

if __name__ == "__main__":
    success = recreate_database()
    sys.exit(0 if success else 1)
