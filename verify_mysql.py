#!/usr/bin/env python3
"""
MySQL database setup and verification script
Checks connection and creates database if needed
"""

import sys
import pymysql
from urllib.parse import urlparse
import os
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from dotenv import load_dotenv

load_dotenv()

def parse_database_url(url: str) -> dict:
    """Parse DATABASE_URL into components"""
    # Handle mysql+pymysql:// format
    if url.startswith("mysql+pymysql://"):
        url = url.replace("mysql+pymysql://", "mysql://", 1)
    
    parsed = urlparse(url)
    
    return {
        "host": parsed.hostname or "localhost",
        "port": parsed.port or 3306,
        "user": parsed.username or "root",
        "password": parsed.password or "",
        "database": parsed.path.lstrip('/') if parsed.path else "code_evaluation"
    }

def check_mysql_connection(config: dict, db_name: str = None) -> bool:
    """Check if we can connect to MySQL"""
    try:
        conn_config = {
            "host": config["host"],
            "port": config["port"],
            "user": config["user"],
            "password": config["password"]
        }
        
        if db_name:
            conn_config["database"] = db_name
        
        connection = pymysql.connect(**conn_config)
        connection.close()
        return True
    except Exception as e:
        print(f"Connection error: {e}")
        return False

def create_database(config: dict) -> bool:
    """Create the database if it doesn't exist"""
    try:
        connection = pymysql.connect(
            host=config["host"],
            port=config["port"],
            user=config["user"],
            password=config["password"]
        )
        
        cursor = connection.cursor()
        
        # Create database
        db_name = config["database"]
        cursor.execute(f"""
            CREATE DATABASE IF NOT EXISTS `{db_name}`
            CHARACTER SET utf8mb4
            COLLATE utf8mb4_unicode_ci
        """)
        
        print(f"✓ Database '{db_name}' created (or already exists)")
        
        # Show databases
        cursor.execute("SHOW DATABASES")
        databases = [row[0] for row in cursor.fetchall()]
        
        if db_name in databases:
            print(f"✓ Verified: '{db_name}' exists in database list")
        
        cursor.close()
        connection.close()
        return True
        
    except Exception as e:
        print(f"❌ Error creating database: {e}")
        return False

def verify_mysql_setup():
    """Main verification function"""
    print("=" * 60)
    print("MySQL Setup and Verification")
    print("=" * 60)
    
    # Get DATABASE_URL from environment
    database_url = os.getenv("DATABASE_URL")
    
    if not database_url:
        print("❌ DATABASE_URL not found in .env file")
        print("\nPlease add to backend/.env:")
        print("DATABASE_URL=mysql+pymysql://root:password@localhost:3306/code_evaluation")
        return False
    
    print(f"\n📋 Configuration:")
    print(f"   DATABASE_URL: {database_url}")
    
    # Parse URL
    config = parse_database_url(database_url)
    print(f"\n🔧 Connection Details:")
    print(f"   Host: {config['host']}")
    print(f"   Port: {config['port']}")
    print(f"   User: {config['user']}")
    print(f"   Database: {config['database']}")
    
    # Check MySQL connection (without database)
    print(f"\n🔌 Testing MySQL connection...")
    if not check_mysql_connection(config):
        print("❌ Cannot connect to MySQL server")
        print("\nTroubleshooting:")
        print("1. Check MySQL is running: Get-Service MySQL*")
        print("2. Verify credentials in .env file")
        print("3. Check port (default: 3306)")
        return False
    
    print("✓ MySQL server is accessible")
    
    # Get MySQL version
    try:
        connection = pymysql.connect(
            host=config["host"],
            port=config["port"],
            user=config["user"],
            password=config["password"]
        )
        cursor = connection.cursor()
        cursor.execute("SELECT VERSION()")
        version = cursor.fetchone()[0]
        print(f"✓ MySQL Version: {version}")
        cursor.close()
        connection.close()
    except Exception as e:
        print(f"⚠ Could not get MySQL version: {e}")
    
    # Create database
    print(f"\n📦 Creating database '{config['database']}'...")
    if not create_database(config):
        return False
    
    # Test connection to database
    print(f"\n🔌 Testing connection to database...")
    if not check_mysql_connection(config, config["database"]):
        print(f"❌ Cannot connect to database '{config['database']}'")
        return False
    
    print(f"✓ Successfully connected to '{config['database']}'")
    
    # Test SQLAlchemy connection
    print(f"\n🔍 Testing SQLAlchemy connection...")
    try:
        from app.database import engine
        from sqlalchemy import text
        
        with engine.connect() as connection:
            result = connection.execute(text("SELECT 1"))
            result.fetchone()
        
        print("✓ SQLAlchemy connection successful")
    except Exception as e:
        print(f"❌ SQLAlchemy connection failed: {e}")
        return False
    
    # Check if tables exist
    print(f"\n📊 Checking database schema...")
    try:
        connection = pymysql.connect(
            host=config["host"],
            port=config["port"],
            user=config["user"],
            password=config["password"],
            database=config["database"]
        )
        cursor = connection.cursor()
        cursor.execute("SHOW TABLES")
        tables = [row[0] for row in cursor.fetchall()]
        
        if tables:
            print(f"✓ Found {len(tables)} tables:")
            for table in tables:
                cursor.execute(f"SELECT COUNT(*) FROM {table}")
                count = cursor.fetchone()[0]
                print(f"   - {table}: {count} records")
        else:
            print("⚠ No tables found. Run 'python seed_database.py' to initialize.")
        
        cursor.close()
        connection.close()
    except Exception as e:
        print(f"⚠ Could not check tables: {e}")
    
    print("\n" + "=" * 60)
    print("✅ MySQL setup verification complete!")
    print("=" * 60)
    
    print("\n📝 Next steps:")
    if not tables:
        print("1. Run: python seed_database.py")
        print("2. Start backend: uvicorn app.main:app --reload")
    else:
        print("1. Start backend: uvicorn app.main:app --reload")
        print("2. Start frontend: cd ../frontend && npm run dev")
    
    return True

if __name__ == "__main__":
    try:
        success = verify_mysql_setup()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\n\nVerification cancelled by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
