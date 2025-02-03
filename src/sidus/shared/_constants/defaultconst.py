"""default constants for various data inputs"""

from dataclasses import dataclass

from numpy import array


@dataclass
class MIFDEFCONST:
    """
    Default constants for multiplex immunofluorescence data.
    """

    MIXING_MATRIX = {
        9: {
            1: "#005592",  # "#0000FF" "#89CFF0","#005592"
            2: "#11FF00",  # "#7BC043",
            3: "#b3b300",  # "#FFF300" "#F4E76F" "#928600" "#FFFF00"
            4: "#D10000",  # "#FF0000" "#EE4035"
            5: "#923D00",  # "#de8f05" "#E8692B" "#F37736"
            6: "#00FFFF",  # "#2CBECC"
            7: "#FE00FE",  # "#e76ff4" "#FF00FF" "#B361B4"
            8: "#808080",
            9: "#000000",
        },
        8: {
            1: "#005592",  # "#0000FF" "#89CFF0","#005592"
            2: "#11FF00",  # "#7BC043",
            3: "#b3b300",  # "#FFF300" "#F4E76F" "#928600" "#FFFF00"
            4: "#D10000",  # "#FF0000" "#EE4035"
            5: "#923D00",  # "#de8f05" "#E8692B" "#F37736"
            6: "#00FFFF",  # "#2CBECC"
            7: "#FE00FE",  # "#e76ff4" "#FF00FF" "#B361B4"
            8: "#000000",
        },
    }
    #
    MIXING_MATRIX_B = array(
        [
            [0.53125, 0.53125, 0.53125],
            [0.06640625, 0.99609375, 0.0],
            [0.81640625, 0.0, 0.0],
            [0.99609375, 0.94921875, 0.0],
            [0.5703125, 0.23828125, 0.0],
            [0.0, 0.46484375, 0.99609375],
            [0.99609375, 0.0, 0.99609375],
            [0.8, 0.8, 0.8],
            [0.0, 0.0, 0.0],
        ]
    )
