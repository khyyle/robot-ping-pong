"""gui_node.py

    Displays a GUI that shows selected release velocity, a button that
    runs the simulation on click, and displays its result.

    Node:           /shot_gui

    Service client: /pingpong/run           std_srvs/srv/Trigger
                        request a shot / simulation run on click
    
    Subscribe:      /pingpong/release_velocity   geometry_msgs/msg/Vector3
                        Selected velocity in the robot base frame (m/s).
                    /pingpong/shot_result   std_msgs/msg/String
                        Display the final shot outcome. 
"""

import signal
from math import hypot

from geometry_msgs.msg import Vector3
import rclpy
from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QApplication, QLabel, QPushButton, QVBoxLayout, QWidget
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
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

        self.velocity_readout = QLabel('Waiting for release velocity...')
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(Vector3, '/pingpong/release_velocity', self.show_release_velocity, qos)

        self.button = QPushButton('Run shot')
        self.button.clicked.connect(self.request_shot)
        self.status = QLabel('Ready.')
        self.status.setWordWrap(True)
        self.create_subscription(String, "/pingpong/shot_result", self.show_shot_result, 1)

        self.pending_shot = None
        self.reply_timer = QTimer(self.window)
        self.reply_timer.setSingleShot(True)
        self.reply_timer.setInterval(3000)  # The simulator allows two seconds for planning.
        self.reply_timer.timeout.connect(lambda: self.finish_shot('No reply from simulator.'))

        layout = QVBoxLayout(self.window)
        layout.addWidget(QLabel('Release velocity (m/s):'))
        layout.addWidget(self.velocity_readout)
        layout.addWidget(self.button)
        layout.addWidget(self.status)
        
        self.window.show()

    def request_shot(self):
        if not self.button.isEnabled():
            return
        if not self.run_client.service_is_ready():
            self.status.setText('Simulation node unavailable.')
            return

        self.button.setEnabled(False)
        self.status.setText('Planning...')
        self.reply_timer.start()
        self.pending_shot = self.run_client.call_async(Trigger.Request())
        self.pending_shot.add_done_callback(self.shot_started)

    def shot_started(self, future):
        # A result or timeout may have arrived before this reply.
        if future is not self.pending_shot:
            return
        self.pending_shot = None
        self.reply_timer.stop()
        try:
            response = future.result()
        except Exception as exc:
            self.finish_shot(f'Could not start shot: {exc}')
            return

        if response.success:
            self.status.setText('Shot running...')
        else:
            self.finish_shot(response.message)

    def finish_shot(self, message):
        future = self.pending_shot
        self.pending_shot = None
        if future is not None:
            self.run_client.remove_pending_request(future)
        self.reply_timer.stop()
        self.button.setEnabled(True)
        self.status.setText(message)

    def show_shot_result(self, msg: String) -> None:
        self.finish_shot(msg.data)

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
