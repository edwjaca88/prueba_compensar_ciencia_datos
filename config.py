import os

class Config:
    """Configuración principal"""
    
    # Rutas de datos
    DATA_PATH = "data/"
    MODEL_PATH = "data/models/"
    
    # Configuración de Flask
    SECRET_KEY = os.environ.get('SECRET_KEY') or 'dev-secret-key'
    DEBUG = True
    
    # Parámetros del sistema de recomendaciones
    RECOMMENDATION_CONFIG = {
        # Pesos por tipo de interacción
        'INTERACTION_WEIGHTS': {
            'Compra': 5.0,
            'Valoracion': 3.0,
            'Comentario': 3.5,
            'Consulta': 1.5
        },
        
        # Multiplicadores por rating
        'RATING_MULTIPLIERS': {
            5.0: 1.5, 4.0: 1.3, 3.0: 1.0, 2.0: 0.7, 1.0: 0.3
        },
        
        # Filtros de negocio
        'MIN_STOCK': 1,
        'MIN_RATING': 2.5,
        'N_RECOMMENDATIONS': 10,
        
        # Parámetros de modelos
        'SVD_FACTORS': 50,
        'TFIDF_MAX_FEATURES': 1000,
        
        # Pesos del ensemble híbrido según actividad del usuario
        'ENSEMBLE_WEIGHTS': {
            'new_user': {'cf': 0.0, 'cb': 0.7, 'pop': 0.3},
            'low_activity': {'cf': 0.4, 'cb': 0.5, 'pop': 0.1},
            'medium_activity': {'cf': 0.6, 'cb': 0.3, 'pop': 0.1},
            'high_activity': {'cf': 0.75, 'cb': 0.2, 'pop': 0.05}
        }
    }