from flask import Flask, render_template
from cnn import cnn_route
from cnn_retak import cnn_route_retak
from cnn_bersih import cnn_route_bersih
from cnn_tebal import cnn_route_tebal

from knn import knn_route
from knn_bersih import knn_route_bersih
from knn_tebal import knn_route_tebal

app = Flask(__name__)

@app.route('/')
def index():
    return render_template('index.html')

# Daftarkan blueprint untuk masing-masing model
app.register_blueprint(cnn_route, url_prefix='/cnn')
app.register_blueprint(cnn_route_retak, url_prefix='/cnnretak')
app.register_blueprint(cnn_route_bersih, url_prefix='/cnnbersih')
app.register_blueprint(cnn_route_tebal, url_prefix='/cnntebal')

app.register_blueprint(knn_route, url_prefix='/knn')
app.register_blueprint(knn_route_bersih, url_prefix='/knnbersih')
app.register_blueprint(knn_route_tebal, url_prefix='/knntebal')

if __name__ == '__main__':
    app.run(debug=True)
