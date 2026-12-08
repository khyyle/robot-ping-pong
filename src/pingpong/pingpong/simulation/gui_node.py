"""gui_node.py

    Displays a GUI that shows selected release velocity, a button that
    runs the simulation on click, and displays its result.

    Node:           /shot_gui

    Service client: /pingpong/run           std_srvs/srv/SetBool
                        False runs the selected shot, True runs the demo.
    
    Subscribe:      /pingpong/release_velocity   geometry_msgs/msg/Vector3
                        Selected velocity in the robot base frame (m/s).
                    /pingpong/shot_result   std_msgs/msg/String
                        Display planning progress and the latest outcome.
"""

import signal
from math import hypot

from geometry_msgs.msg import Vector3
import rclpy
from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QApplication, QLabel, QPushButton, QVBoxLayout, QWidget
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.task import Future
from std_msgs.msg import String
from std_srvs.srv import SetBool



class ShotGUI(Node):
    def __init__(self, name: str):
        super().__init__(name)
        self.run_client = self.create_client(SetBool, '/pingpong/run')

        self.app = QApplication([])
        self.window = QWidget()
        self.window.setWindowTitle('Ping-pong sim')
        self.window.setMinimumWidth(300)
        self.window.setMinimumHeight(220)

        self.velocity_readout = QLabel('Waiting for release velocity...')
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(Vector3, '/pingpong/release_velocity', self.show_release_velocity, qos)

        self.button = QPushButton('Run shot')
        self.button.clicked.connect(lambda: self.request_shot(False))
        self.status = QLabel('Ready.')
        self.status.setWordWrap(True)
        self.create_subscription(String, "/pingpong/shot_result",
                                 lambda msg: self.status.setText(msg.data), 10)

        self.pending_shot = None

        self.demo_button = QPushButton('Demo')
        self.demo_button.clicked.connect(lambda: self.request_shot(True))

        layout = QVBoxLayout(self.window)
        layout.addWidget(QLabel('Release velocity (m/s):'))
        layout.addWidget(self.velocity_readout)
        layout.addWidget(self.button)
        layout.addWidget(self.demo_button)
        layout.addWidget(self.status)
        
        self.window.show()

    def request_shot(self, demo: bool = False) -> None:
        if self.pending_shot is not None:
            return
        if not self.run_client.service_is_ready():
            self.status.setText('Simulation node unavailable.')
            return

        self.button.setEnabled(False)
        self.demo_button.setEnabled(False)
        if demo:
            self.demo_button.setText('Running demo…')
        self.status.setText('Planning...')
        self.pending_shot = self.run_client.call_async(SetBool.Request(data=demo))
        self.pending_shot.add_done_callback(self.finish_run)

    def finish_run(self, future: Future) -> None:
        self.pending_shot = None
        self.button.setEnabled(True)
        self.demo_button.setEnabled(True)
        self.demo_button.setText('Demo')
        try:
            self.status.setText(future.result().message)
        except Exception as exc:
            self.status.setText(f'Could not run shot: {exc}')

    def show_release_velocity(self, velocity: Vector3) -> None:
        speed = hypot(velocity.x, velocity.y, velocity.z)
        self.velocity_readout.setText(
            f'  ({velocity.x:+.2f}, {velocity.y:+.2f}, {velocity.z:+.2f})\n'
            f'  Speed {speed:.2f} m/s'
        )

    def run(self):
        signal.signal(signal.SIGINT, self.kill)
        
        # Process marker edits and shot results while Qt handles user input.
        timer = QTimer(self.window)
        timer.timeout.connect(lambda: rclpy.spin_once(self, timeout_sec=0))
        timer.start(50)
        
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
