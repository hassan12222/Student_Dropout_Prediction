from flask import Flask


def create_app():

    app = Flask(
        __name__,
        template_folder="../templates",
        static_folder="../static"
    )

    # ========================================================
    # FLASK CONFIGURATION
    # ========================================================

    app.config["SECRET_KEY"] = "student_dropout_secret_key"


    # ========================================================
    # DATABASE INITIALIZATION
    # ========================================================

    from app.database import init_database

    init_database()


    # ========================================================
    # REGISTER ROUTES
    # ========================================================

    from app.routes import main

    app.register_blueprint(main)


    return app