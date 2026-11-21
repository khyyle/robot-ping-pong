"""gui_node.py

    Displays a button that runs the simulation on click and displays results. 

    Node:           /shot_gui

    Service client: /pingpong/run           std_srvs/srv/Trigger
                        request a shot / simulation run on click
    
    Subscribe:      /pingpong/shot_result   std_msgs/msg/String
                        Display the final shot outcome. 
"""

import signal

import rclpy
from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QApplication, QLabel, QPushButton, QVBoxLayout, QWidget
from rclpy.node import Node
from std_msgs.msg import String
from std_srvs.srv import Trigger


class ShotGUI(Node):
    def __init__(self, name: str):
        super().__init__(name)
        self.run_client = self.create_client(Trigger, '/pingpong/run')

        self.app = QApplication([])
        self.window = QWidget()
        self.window.setWindowTitle('Ping-pong sim')
        self.window.setMinimumWidth(300)

        self.button = QPushButton('Run shot')
        self.button.clicked.connect(self.request_shot)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.create_subscription(String, "/pingpong/shot_result", self.show_shot_result, 1)

        layout = QVBoxLayout(self.window)
        layout.addWidget(self.button)
        layout.addWidget(self.status)
        
        self.window.show()

    def request_shot(self):
        if not self.run_client.service_is_ready():
            self.status.setText('Simulation node unavailable.')
            return

        future = self.run_client.call_async(Trigger.Request())
        rclpy.spin_until_future_complete(self, future, timeout_sec=0.5)

        if future.done():
            self.status.setText(future.result().message)
        else:
            self.run_client.remove_pending_request(future)
            self.status.setText('No reply from simulator.')

    def show_shot_result(self, msg: String) -> None:
        self.status.setText(msg.data)

    def run(self):
        signal.signal(signal.SIGINT, self.kill)
        
        # Deliver shot results and handle Ctrl-C while Qt waits for the next click.
        timer = QTimer(self.window)
        timer.timeout.connect(lambda: rclpy.spin_once(self, timeout_sec=0))
        timer.start(250)
        
        self.app.exec_()

    def kill(self, signum, frame):
        self.window.close()



def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = ShotGUI('shot_gui')
    
    node.run()

    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()