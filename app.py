from flask import Flask, request, jsonify
from flask_cors import CORS
import os
from config import Config
from models import RecommendationSystem

# Crear la aplicación Flask
app = Flask(__name__)
app.config.from_object(Config)

# Configurar CORS
CORS(app)

# Inicializar el sistema de recomendaciones
rec_system = RecommendationSystem(Config.RECOMMENDATION_CONFIG)

# Variable global para controlar si el sistema está listo
system_ready = False

def initialize_system():
    """Inicializa el sistema de recomendaciones"""
    global system_ready
    
    try:
        # Intentar cargar modelos pre-entrenados
        if rec_system.load_models(Config.MODEL_PATH):
            system_ready = True
            print("✅ Sistema listo con modelos pre-entrenados")
        else:
            print("⚠️  No hay modelos pre-entrenados. Use /train para entrenar el sistema")
            
    except Exception as e:
        print(f"❌ Error inicializando sistema: {e}")

# Inicializar al arrancar
with app.app_context():
    initialize_system()

@app.route('/')
def home():
    """Página de inicio con información de la API"""
    return jsonify({
        'service': 'Recommendation System API',
        'version': '1.0.0',
        'status': 'running',
        'system_ready': system_ready,
        'endpoints': {
            'recommendations': 'GET /recommendations?user_id=123',
            'similar_products': 'GET /similar-products?product_name=iPhone',
            'popular_products': 'GET /popular-products',
            'train': 'POST /train',
            'health': 'GET /health'
        }
    })

@app.route('/health')
def health_check():
    """Health check del sistema"""
    return jsonify({
        'status': 'healthy' if system_ready else 'not_ready',
        'system_trained': system_ready,
        'models_loaded': rec_system.is_trained
    })

@app.route('/recommendations')
def get_recommendations():
    """
    Obtener recomendaciones para un usuario
    
    Parámetros:
    - user_id (int): ID del usuario
    - n_recommendations (int): Número de recomendaciones (default: 10)
    
    Ejemplo: /recommendations?user_id=123&n_recommendations=5
    """
    if not system_ready:
        return jsonify({
            'error': 'Sistema no está listo. Use /train para entrenar primero'
        }), 503
    
    try:
        # Obtener parámetros
        user_id = request.args.get('user_id', type=int)
        n_recommendations = request.args.get('n_recommendations', default=10, type=int)
        
        if not user_id:
            return jsonify({'error': 'user_id es requerido'}), 400
            
        if n_recommendations < 1 or n_recommendations > 50:
            return jsonify({'error': 'n_recommendations debe estar entre 1 y 50'}), 400
        
        # Obtener recomendaciones
        recommendations = rec_system.get_recommendations(user_id, n_recommendations)
        
        return jsonify({
            'user_id': user_id,
            'recommendations': recommendations,
            'total': len(recommendations)
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/similar-products')
def get_similar_products():
    """
    Obtener productos similares a uno dado
    
    Parámetros:
    - product_name (str): Nombre del producto
    - n_similar (int): Número de productos similares (default: 5)
    
    Ejemplo: /similar-products?product_name=iPhone&n_similar=3
    """
    if not system_ready:
        return jsonify({
            'error': 'Sistema no está listo. Use /train para entrenar primero'
        }), 503
    
    try:
        product_name = request.args.get('product_name')
        n_similar = request.args.get('n_similar', default=5, type=int)
        
        if not product_name:
            return jsonify({'error': 'product_name es requerido'}), 400
            
        if n_similar < 1 or n_similar > 20:
            return jsonify({'error': 'n_similar debe estar entre 1 y 20'}), 400
        
        # Obtener productos similares usando content-based
        similar_products = rec_system.cb_engine.get_similar_products(product_name, n_similar)
        
        formatted_similar = [
            {
                'product_name': name,
                'similarity_score': round(score, 3)
            }
            for name, score in similar_products
        ]
        
        return jsonify({
            'query_product': product_name,
            'similar_products': formatted_similar,
            'total': len(formatted_similar)
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/popular-products')
def get_popular_products():
    """
    Obtener productos más populares
    
    Parámetros:
    - n_products (int): Número de productos (default: 10)
    
    Ejemplo: /popular-products?n_products=15
    """
    if not system_ready:
        return jsonify({
            'error': 'Sistema no está listo. Use /train para entrenar primero'
        }), 503
    
    try:
        n_products = request.args.get('n_products', default=10, type=int)
        
        if n_products < 1 or n_products > 50:
            return jsonify({'error': 'n_products debe estar entre 1 y 50'}), 400
        
        # Obtener productos populares
        popular_scores = rec_system.pop_engine.predict_for_user()
        
        # Ordenar por popularidad
        sorted_popular = sorted(
            popular_scores.items(),
            key=lambda x: x[1]['score'],
            reverse=True
        )
        
        formatted_popular = [
            {
                'product_name': name,
                'popularity_score': round(data['score'], 3),
                'category': data.get('category', 'Popular')
            }
            for name, data in sorted_popular[:n_products]
        ]
        
        return jsonify({
            'popular_products': formatted_popular,
            'total': len(formatted_popular)
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/train', methods=['POST'])
def train_system():
    """
    Entrenar el sistema de recomendaciones
    
    Este endpoint carga los datos y entrena todos los modelos.
    Puede tomar varios minutos.
    """
    global system_ready
    
    try:
        print("🚀 Iniciando entrenamiento del sistema...")
        
        # Cargar datos
        rec_system.load_data(Config.DATA_PATH)
        
        # Entrenar
        rec_system.train()
        
        # Guardar modelos
        rec_system.save_models(Config.MODEL_PATH)
        
        system_ready = True
        
        return jsonify({
            'status': 'success',
            'message': 'Sistema entrenado correctamente',
            'models_saved': True
        })
        
    except Exception as e:
        system_ready = False
        return jsonify({
            'status': 'error',
            'message': f'Error entrenando sistema: {str(e)}'
        }), 500

@app.route('/status')
def get_status():
    """Obtener estado detallado del sistema"""
    try:
        status = {
            'system_ready': system_ready,
            'models_trained': rec_system.is_trained,
            'engines': {
                'collaborative_filtering': rec_system.cf_engine.is_trained,
                'content_based': rec_system.cb_engine.is_trained,
                'popularity': rec_system.pop_engine.is_trained
            }
        }
        
        if system_ready and rec_system.data:
            status['data_info'] = {
                'users': len(rec_system.data.get('users', [])),
                'products': len(rec_system.data.get('products', [])),
                'interactions': len(rec_system.data.get('interactions', []))
            }
            
        return jsonify(status)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# Manejador de errores
@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Endpoint no encontrado'}), 404

@app.errorhandler(405)
def method_not_allowed(error):
    return jsonify({'error': 'Método no permitido'}), 405

@app.errorhandler(500)
def internal_error(error):
    return jsonify({'error': 'Error interno del servidor'}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)