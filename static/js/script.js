/* ============================================================
   STUDENTGUARD JAVASCRIPT
============================================================ */


/* ============================================================
   FORM SUBMISSION
============================================================ */

document.addEventListener(
    "DOMContentLoaded",
    function () {

        const form =
            document.querySelector(
                ".prediction-form"
            );


        if (form) {

            form.addEventListener(
                "submit",
                function () {

                    const button =
                        form.querySelector(
                            "button[type='submit']"
                        );


                    if (button) {

                        button.disabled = true;

                        button.innerHTML =
                            "Analyzing Student...";

                    }

                }
            );

        }


        /* ----------------------------------------------------
           NUMBER INPUT VALIDATION
        ---------------------------------------------------- */

        const numberInputs =
            document.querySelectorAll(
                "input[type='number']"
            );


        numberInputs.forEach(
            function (input) {

                input.addEventListener(
                    "input",
                    function () {

                        if (
                            input.value !== "" &&
                            input.value < 0
                        ) {

                            input.value = 0;

                        }

                    }
                );

            }
        );


        /* ----------------------------------------------------
           AUTO HIDE FLASH MESSAGES
        ---------------------------------------------------- */

        const alerts =
            document.querySelectorAll(
                ".alert"
            );


        alerts.forEach(
            function (alert) {

                setTimeout(
                    function () {

                        alert.style.display =
                            "none";

                    },
                    5000
                );

            }
        );

    }
);