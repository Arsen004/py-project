# Troubleshooting Guide

## CORS Errors

If you're getting CORS errors, make sure:

1. **Backend is running** on `http://localhost:8000`
2. **Frontend is running** on `http://localhost:5173`
3. **CORS middleware is configured** in `backend/main.py`
4. **Browser console** shows the actual error (not just CORS)

## 500 Internal Server Error

If you're getting 500 errors:

1. **Check backend logs** - the server should print traceback
2. **Verify database** - SQLite database should be created automatically
3. **Check dependencies** - make sure all packages are installed:
   ```bash
   pip install -r requirements.txt
   ```
4. **Verify imports** - make sure all modules can be imported:
   ```bash
   python -c "from main import app; print('OK')"
   ```

## Common Issues

### Issue: "No 'Access-Control-Allow-Origin' header"

**Solution**: 
- Make sure CORS middleware is added BEFORE routes in `main.py`
- Check that backend is running on port 8000
- Verify frontend URL matches CORS allowed origins

### Issue: "500 Internal Server Error" on /register

**Possible causes**:
- Database not created
- Missing dependencies
- SQLAlchemy version incompatibility

**Solution**:
- Delete `image_classifier.db` and restart server
- Reinstall dependencies: `pip install -r requirements.txt`
- Check backend logs for specific error

### Issue: Authentication not working

**Solution**:
- Verify JWT token is stored in localStorage
- Check that token is sent in Authorization header
- Verify token hasn't expired (30 minutes by default)

## Testing the API

You can test the API directly using curl:

```bash
# Register
curl -X POST "http://localhost:8000/register" \
  -H "Content-Type: application/json" \
  -d '{"username":"test","email":"test@test.com","password":"test123"}'

# Login
curl -X POST "http://localhost:8000/login" \
  -H "Content-Type: application/json" \
  -d '{"username":"test","password":"test123"}'
```

## Debug Mode

To see detailed error messages, the backend prints tracebacks to console. Check the terminal where you're running `uvicorn` or `python run.py`.

