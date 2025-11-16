# Smart Image Classifier - Backend

FastAPI backend for image classification using ResNet18 on CIFAR-10 dataset.

## Setup

1. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Run the server:
```bash
uvicorn main:app --reload
```

The API will be available at `http://localhost:8000`

## API Endpoints

- `POST /register` - Register a new user
- `POST /login` - Login and get JWT token
- `POST /predict` - Upload image and get prediction (requires authentication)
- `GET /history` - Get user's upload history (requires authentication)

## Database

SQLite database will be created automatically as `image_classifier.db` in the backend directory.

## Note

The model uses a randomly initialized ResNet18 architecture. For production use, you should train the model on CIFAR-10 dataset and load the trained weights.

