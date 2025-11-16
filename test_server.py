#!/usr/bin/env python
"""Quick test script to verify backend setup"""

import sys

def test_imports():
    """Test that all modules can be imported"""
    print("Testing imports...")
    try:
        from database import engine, get_db, Base
        print("✓ database imported")
        
        from models import User, Upload
        print("✓ models imported")
        
        from schemas import UserCreate, UserResponse, Token, LoginRequest, UploadResponse
        print("✓ schemas imported")
        
        from auth import verify_password, get_password_hash, create_access_token, get_current_user
        print("✓ auth imported")
        
        from ml_model import predict_image, load_model
        print("✓ ml_model imported")
        
        from main import app
        print("✓ main imported")
        
        print("\n✓ All imports successful!")
        return True
    except Exception as e:
        print(f"\n✗ Import failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_database():
    """Test database connection"""
    print("\nTesting database...")
    try:
        from database import engine, Base
        from models import User, Upload
        
        # Try to create tables
        Base.metadata.create_all(bind=engine)
        print("✓ Database tables created")
        
        # Test connection
        from sqlalchemy.orm import Session
        from database import SessionLocal
        db = SessionLocal()
        db.close()
        print("✓ Database connection successful")
        return True
    except Exception as e:
        print(f"\n✗ Database test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_auth():
    """Test authentication functions"""
    print("\nTesting auth...")
    try:
        from auth import get_password_hash, verify_password
        
        password = "test123"
        hashed = get_password_hash(password)
        assert verify_password(password, hashed)
        assert not verify_password("wrong", hashed)
        print("✓ Password hashing works")
        
        from auth import create_access_token
        token = create_access_token(data={"sub": "test"})
        assert token
        print("✓ Token creation works")
        return True
    except Exception as e:
        print(f"\n✗ Auth test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    print("=" * 50)
    print("Backend Setup Test")
    print("=" * 50)
    
    success = True
    success &= test_imports()
    success &= test_database()
    success &= test_auth()
    
    print("\n" + "=" * 50)
    if success:
        print("✓ All tests passed! Backend should work.")
        sys.exit(0)
    else:
        print("✗ Some tests failed. Check the errors above.")
        sys.exit(1)

