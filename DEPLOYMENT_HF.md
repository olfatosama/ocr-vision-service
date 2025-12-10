# Deploying to Hugging Face Spaces

This guide will walk you through deploying your OCR + Vision Vector Service to Hugging Face Spaces.

## Prerequisites

1. **Hugging Face Account**: Sign up at [huggingface.co](https://huggingface.co) if you don't have one
2. **Git**: Make sure Git is installed and configured
3. **Hugging Face CLI** (optional but recommended): Install with `pip install huggingface_hub[cli]`

## Step-by-Step Deployment

### Step 1: Prepare Your Repository

1. **Initialize Git** (if not already done):
   ```bash
   git init
   git add .
   git commit -m "Initial commit for HF Spaces deployment"
   ```

2. **Verify Required Files**:
   - ✅ `Dockerfile` - Docker configuration for the service
   - ✅ `app.py` - Entry point for HF Spaces
   - ✅ `requirements.txt` - Python dependencies
   - ✅ `main.py` - Your FastAPI application
   - ✅ `.gitignore` - Git ignore file

### Step 2: Create a Hugging Face Space

1. **Go to Hugging Face Spaces**: Visit [huggingface.co/spaces](https://huggingface.co/spaces)
2. **Click "Create new Space"**
3. **Fill in the details**:
   - **Space name**: `your-username/ocr-vision-service` (or any name you prefer)
   - **SDK**: Select **Docker**
   - **Visibility**: Choose Public or Private
   - **Hardware**: 
     - For CPU-only: Select "CPU basic"
     - For GPU (recommended for faster model loading): Select "GPU" (may require upgrade)
   - **Storage**: Select if you need persistent storage (for ChromaDB)

4. **Click "Create Space"**

### Step 3: Push Your Code to Hugging Face

You have two options:

#### Option A: Using Git (Recommended)

1. **Add Hugging Face as a remote**:
   ```bash
   git remote add hf https://huggingface.co/spaces/YOUR_USERNAME/YOUR_SPACE_NAME
   ```

2. **Push your code**:
   ```bash
   git push hf main
   ```
   (Replace `main` with your branch name if different)

#### Option B: Using Hugging Face CLI

1. **Login to Hugging Face**:
   ```bash
   huggingface-cli login
   ```

2. **Clone your Space**:
   ```bash
   git clone https://huggingface.co/spaces/YOUR_USERNAME/YOUR_SPACE_NAME
   cd YOUR_SPACE_NAME
   ```

3. **Copy your files**:
   ```bash
   cp -r /path/to/your/ocr2/* .
   ```

4. **Commit and push**:
   ```bash
   git add .
   git commit -m "Deploy OCR service"
   git push
   ```

### Step 4: Configure Environment Variables

1. **Go to your Space settings**: Click on the "Settings" tab in your Space
2. **Add Environment Variables**:
   - Click "Variables and secrets"
   - Add the following variables:
     - `API_TOKEN`: Your secret token for the `/v1/extract` endpoint
     - `LAZY_LOAD_MODELS`: Set to `true` for faster startup (recommended)
     - `DB_PATH`: `/app/chroma_db` (default, usually fine)
     - `MAX_FILE_SIZE`: `10485760` (10MB, adjust as needed)

3. **Save the settings**

### Step 5: Wait for Build and Deployment

1. **Monitor the build**: Go to the "Logs" tab in your Space to see the build progress
2. **First build takes time**: The initial build will take 10-20 minutes as it:
   - Downloads the Docker base image
   - Installs system dependencies (Tesseract, Poppler, etc.)
   - Installs Python packages
   - Downloads ML models on first use

3. **Check for errors**: If the build fails, check the logs for errors

### Step 6: Test Your Deployment

1. **Access your Space**: Once deployed, your Space will be available at:
   ```
   https://YOUR_USERNAME-YOUR_SPACE_NAME.hf.space
   ```

2. **Test the health endpoint**:
   ```bash
   curl https://YOUR_USERNAME-YOUR_SPACE_NAME.hf.space/
   ```

3. **Access API documentation**:
   ```
   https://YOUR_USERNAME-YOUR_SPACE_NAME.hf.space/docs
   ```

4. **Test OCR endpoint**:
   ```bash
   curl -X POST "https://YOUR_USERNAME-YOUR_SPACE_NAME.hf.space/v1/extract" \
     -H "Authorization: Bearer YOUR_API_TOKEN" \
     -F "image=@test.jpg" \
     -F "language=en" \
     -F "output_format=json"
   ```

## Important Notes

### Hardware Requirements

- **CPU**: Works but slower model loading
- **GPU**: Recommended for better performance (may require Hugging Face Pro subscription)
- **Storage**: Consider adding persistent storage if you want ChromaDB data to persist across restarts

### Model Loading

- **First Request**: The first request after deployment will be slow as models download and load
- **Lazy Loading**: With `LAZY_LOAD_MODELS=true`, models load on first use (faster startup)
- **Preload**: You can call `/api/v1/preload` to pre-warm models after deployment

### File Size Limits

- Default max file size: 10MB
- Adjust `MAX_FILE_SIZE` environment variable if needed
- Hugging Face Spaces may have additional limits

### API Token Security

- **Change the default token**: Always set a strong `API_TOKEN` in environment variables
- **Don't commit tokens**: Never commit API tokens to Git
- **Use Secrets**: Use Hugging Face's secrets feature for sensitive values

### Database Persistence

- ChromaDB data is stored in `/app/chroma_db`
- **Without persistent storage**: Data is lost on restart
- **With persistent storage**: Data persists across restarts (recommended for production)

## Troubleshooting

### Build Fails

1. **Check Dockerfile**: Ensure all dependencies are listed
2. **Check logs**: Look for specific error messages in the build logs
3. **Test locally**: Build the Docker image locally first:
   ```bash
   docker build -t ocr-service .
   docker run -p 7860:7860 ocr-service
   ```

### Models Don't Load

1. **Check internet connection**: Models download from Hugging Face Hub
2. **Check disk space**: Ensure you have enough storage
3. **Check logs**: Look for model download errors

### API Returns 500 Errors

1. **Check application logs**: Go to the "Logs" tab in your Space
2. **Check environment variables**: Ensure all required variables are set
3. **Test locally**: Run the service locally to debug

### Slow Performance

1. **Use GPU**: Upgrade to GPU hardware if available
2. **Preload models**: Call `/api/v1/preload` after deployment
3. **Enable lazy loading**: Set `LAZY_LOAD_MODELS=true` for faster startup

## Updating Your Deployment

1. **Make changes locally**
2. **Commit changes**:
   ```bash
   git add .
   git commit -m "Update service"
   ```
3. **Push to Hugging Face**:
   ```bash
   git push hf main
   ```
4. **Wait for rebuild**: Hugging Face will automatically rebuild your Space

## Additional Resources

- [Hugging Face Spaces Documentation](https://huggingface.co/docs/hub/spaces)
- [Docker Spaces Guide](https://huggingface.co/docs/hub/spaces-sdks-docker)
- [Environment Variables Guide](https://huggingface.co/docs/hub/spaces-config#environment-variables)

## Support

If you encounter issues:
1. Check the Space logs
2. Review the Hugging Face Spaces documentation
3. Check GitHub issues for similar problems
4. Contact Hugging Face support if needed

