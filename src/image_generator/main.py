import os
import io
import time
from flask import Flask, render_template_string, request, url_for
from huggingface_hub import InferenceClient

app = Flask(__name__)

STATIC_DIR = os.path.join(app.root_path, 'static')
if not os.path.exists(STATIC_DIR):
    os.makedirs(STATIC_DIR)

# Setup the Hugging Face Client
client = InferenceClient(
    api_key=os.environ.get("HF_TOKEN"),
)

def generate_tutorial(components):
    # CRITICAL FIX: We make a direct post request to the model's server address.
    # This bypasses the paid routing providers completely.
    image = client.text_to_image(
        prompt=components,
        model="black-forest-labs/FLUX.1-schnell",
        width=1024,
        height=1024
    )
    return image

@app.route('/', methods=['GET'])
def hello():
    return render_template_string('''
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no">
        <title>Infinite Image Generator</title>
        
        <link rel="preconnect" href="https://googleapis.com">
        <link rel="preconnect" href="https://gstatic.com" crossorigin>
        <link href="https://googleapis.com/css2?family=Cinzel:wght@500;700&family=Instrument+Sans:ital,wght@0,400;0,600;1,400&display=swap" rel="stylesheet">
        
        <style>
            :root {
                --bg-color: #fcfbfa;
                --text-main: #2c2a29;
                --text-muted: #706c68;
                --border-color: #e6e2de;
                --accent-color: #4a5d4e;
                --accent-hover: #3b4b3f;
                --card-bg: #ffffff;
            }

            body {
                font-family: 'Instrument Sans', sans-serif;
                background-color: var(--bg-color);
                color: var(--text-main);
                margin: 0;
                padding: 20px 16px;
                line-height: 1.6;
                -webkit-font-smoothing: antialiased;
            }

            .container {
                width: 100%;
                max-width: 600px;
                margin: 0 auto;
                box-sizing: border-box;
            }

            h1 {
                font-family: 'Cinzel', serif;
                font-weight: 700;
                font-size: 1.8rem;
                text-align: center;
                letter-spacing: 1px;
                margin: 20px 0 30px 0;
                color: var(--text-main);
                border-bottom: 1px solid var(--border-color);
                padding-bottom: 15px;
            }

            .form-group {
                margin-bottom: 20px;
            }

            .form-label {
                display: block;
                font-weight: 600;
                font-size: 0.85rem;
                margin-bottom: 8px;
                letter-spacing: 0.5px;
            }

            .form-control {
                width: 100%;
                padding: 12px;
                font-size: 1rem;
                font-family: inherit;
                border: 1px solid var(--border-color);
                border-radius: 4px;
                background-color: var(--card-bg);
                color: var(--text-main);
                box-sizing: border-box;
                -webkit-appearance: none;
            }

            .form-group input:focus {
                outline: none;
                border-color: var(--accent-color);
            }

            .btn-primary {
                width: 100%;
                padding: 14px;
                font-size: 0.95rem;
                font-weight: 600;
                font-family: inherit;
                background-color: var(--accent-color);
                color: #ffffff;
                border: none;
                border-radius: 4px;
                cursor: pointer;
                letter-spacing: 0.5px;
                box-sizing: border-box;
            }

            .btn-primary:hover {
                background-color: var(--accent-hover);
            }

            .card {
                background-color: var(--card-bg);
                border: 1px solid var(--border-color);
                border-radius: 4px;
                margin-top: 30px;
                box-shadow: 0 4px 20px rgba(0, 0, 0, 0.01);
                overflow: hidden;
                width: 100%;
                box-sizing: border-box;
            }

            .card-header {
                padding: 12px 16px;
                background-color: var(--bg-color);
                border-bottom: 1px solid var(--border-color);
                display: flex;
                justify-content: space-between;
                align-items: center;
                font-weight: 600;
                font-size: 0.8rem;
                letter-spacing: 0.5px;
            }

            .btn-secondary {
                background-color: transparent;
                border: 1px solid var(--border-color);
                color: var(--text-muted);
                padding: 6px 12px;
                font-size: 0.75rem;
                font-weight: 600;
                border-radius: 4px;
                cursor: pointer;
            }

            .card-body {
                padding: 20px;
                display: flex;
                flex-direction: column;
                align-items: center;
                justify-content: center;
                min-height: 180px;
                box-sizing: border-box;
            }

            #output {
                font-size: 0.9rem;
                color: var(--text-muted);
                margin: 0 0 10px 0;
                text-align: center;
            }

            #myImage {
                width: 100%;
                height: auto;
                max-height: 400px;
                object-fit: contain;
                border-radius: 2px;
                box-shadow: 0 4px 20px rgba(0, 0, 0, 0.04);
                box-sizing: border-box;
            }

            @media (min-width: 480px) {
                body { padding: 40px 20px; }
                h1 { font-size: 2.2rem; margin-bottom: 40px; }
                .card-body { padding: 30px; }
                .form-label { font-size: 0.95rem; }
                .btn-primary { font-size: 1rem; }
            }
        </style>
    </head>
    <body>
    <div class="container">
        <h1>Studio Generator</h1>
        
        <form id="tutorial-form" onsubmit="event.preventDefault(); generateTutorial();">
            <div class="form-group">
                <label for="components" class="form-label">IMAGE DESCRIPTION</label>
                <input type="text" class="form-control" id="components" name="components" placeholder="A stone villa surrounded by olive trees..." required>
            </div>
            <button type="submit" class="btn-primary">Generate Masterpiece</button>
        </form>
        
        <div class="card">
            <div class="card-header">
                <span>CANVAS OUTPUT</span>
                <button class="btn-secondary" onclick="copyToClipboard()">Copy Link</button>
            </div>
            <div class="card-body">
                <p id="output">Your artwork will appear here</p>
                <img id="myImage" src="" alt="">
            </div>
        </div>
    </div>

    <script>
    async function generateTutorial() {
        const components = document.querySelector('#components').value;
        const output = document.querySelector('#output');
        const imgElement = document.getElementById('myImage');
        
        output.textContent = 'Generating an image for you...';
        
        const response = await fetch('/generate', {
            method: 'POST',
            body: new FormData(document.querySelector('#tutorial-form'))
        });
        
        const imageUrl = await response.text();
        
        if (imageUrl.startsWith('Error:')) {
            output.textContent = imageUrl;
            imgElement.style.display = 'none';
        } else {
            imgElement.src = imageUrl;
            output.textContent = 'Done!';
            imgElement.style.display = 'block';
        }
    }
    
    function copyToClipboard() {
        const imgElement = document.getElementById('myImage');
        const imageUrl = imgElement.src;
        if (!imageUrl || imgElement.style.display === 'none') return alert('No image to copy!');
        
        const textarea = document.createElement('textarea');
        textarea.value = imageUrl;
        document.body.appendChild(textarea);
        textarea.select();
        document.execCommand('copy');
        document.body.removeChild(textarea);
        alert('Copied to clipboard');
    }
    </script>
    </body>
    </html>
    ''')

@app.route('/generate', methods=['POST'])
def generate():
    components = request.form['components']
    try:
        pil_img = generate_tutorial(components)
        
        filename = f"image_{int(time.time())}.jpg"
        filepath = os.path.join(STATIC_DIR, filename)
        
        pil_img.save(filepath, 'JPEG')
        file_url = url_for('static', filename=filename, _external=True)
        
        return file_url
        
    except Exception as e:
        # Send error text safely back to your Javascript front end to show on screen
        return f"Error: {str(e)}", 200

if __name__ == '__main__':            
    app.run(host='0.0.0.0', port=8080)
